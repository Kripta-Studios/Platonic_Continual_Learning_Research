"""Conditional Pre-RoPE block reuse with trailing-token recomputation on LongStream."""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers.models.qwen3.modeling_qwen3 import rotate_half

from .breakeven import DecodeGraph
from .protocol import SEEDS
from .reader import Reader, write_json
from .stats import paired_interval
from .stream_v2 import long_passages


def rotation(keys, cos, sin, inverse=False):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    if inverse:
        return (keys * cos - rotate_half(keys) * sin) / (cos.square() + sin.square())
    return keys * cos + rotate_half(keys) * sin


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def cache_blocks(reader, prefix, block=128):
    n = len(prefix) // block
    if n < 1:
        raise ValueError("Block cache requires at least one full block")
    ids = torch.tensor(prefix[: n * block], device=reader.device).reshape(n, block)
    keys = []

    def capture(module, inputs, output):
        keys.append(output.transpose(1, 2))

    hooks = [
        layer.self_attn.k_norm.register_forward_hook(capture)
        for layer in reader.decoder.model.layers
    ]
    try:
        states = reader.decoder.model(input_ids=ids, use_cache=True).past_key_values
    finally:
        for hook in hooks:
            hook.remove()
    layers = [(k.cpu(), layer.values.cpu()) for k, layer in zip(keys, states.layers, strict=True)]
    return layers, n * block


@torch.inference_mode()
def restore(engine, blocks):
    n, h, l, d = blocks[0][0].shape
    device = engine.cache.layers[0].keys.device
    positions = torch.arange(n * l, device=device).reshape(n, l)
    cos, sin = engine.reader.decoder.model.rotary_emb(engine.cache.layers[0].keys, positions)
    for layer, (k, v) in zip(engine.cache.layers, blocks, strict=True):
        k = k.to(device)
        k = rotation(k, cos, sin)
        layer.keys[:, :, : n * l].copy_(k.transpose(0, 1).reshape(1, h, n * l, d))
        layer.values[:, :, : n * l].copy_(v.to(device).transpose(0, 1).reshape(1, h, n * l, d))
        layer.cumulative_length.fill_(n * l)


class SelectedPositions:
    def __init__(self, cache, positions, length):
        self.cache, self.positions, self.length = cache, positions, length

    def update(self, keys, values, layer_idx):
        layer = self.cache.layers[layer_idx]
        layer.keys.index_copy_(2, self.positions, keys)
        layer.values.index_copy_(2, self.positions, values)
        return layer.keys[:, :, : self.length], layer.values[:, :, : self.length]


@torch.inference_mode()
def blend(engine, prefix):
    """Rank positions by layer-one value drift, then recompute them with causal attention."""
    model = engine.reader.decoder.model
    ids = torch.tensor([prefix], device=engine.reader.device)
    positions = torch.arange(len(prefix), device=ids.device)
    hidden = model.embed_tokens(ids)
    pos_emb = model.rotary_emb(hidden, positions[None, :])
    mask = positions[None, :] <= positions[:, None]
    hidden = model.layers[0](hidden, attention_mask=mask[None, None], position_embeddings=pos_emb)
    layer = model.layers[1]
    values = layer.self_attn.v_proj(layer.input_layernorm(hidden))
    cached = engine.cache.layers[1].values[:, :, : len(prefix)].transpose(1, 2).reshape_as(values)
    drift = (values.float() - cached.float()).square().mean(-1)[0]
    selected = drift.topk(max(1, len(prefix) // 10)).indices.sort().values
    patch = SelectedPositions(engine.cache, selected, len(prefix))
    hidden = hidden[:, selected]
    pos_emb = model.rotary_emb(hidden, selected[None, :])
    mask = (positions[None, :] <= selected[:, None])[None, None]
    for layer in model.layers[1:]:
        hidden = layer(
            hidden, attention_mask=mask, position_embeddings=pos_emb, past_key_values=patch
        )


@torch.inference_mode()
def decode(engine, tokens, blocks, prefix=()):
    reader = engine.reader
    engine.cache.reset()
    if blocks:
        restore(engine, blocks)
        if len(prefix) > 128:
            blend(engine, prefix)
    ids = torch.tensor([tokens], device="cuda")
    logits = reader.decoder(
        input_ids=ids, past_key_values=engine.cache, use_cache=True, logits_to_keep=1
    ).logits
    engine.token.copy_(logits[:, -1].argmax(-1, keepdim=True))
    generated = [engine.token.clone()]
    for _ in range(11):
        engine.graph.replay()
        generated.append(engine.token.clone())
    generated = torch.cat(generated, dim=1)[0].tolist()
    end = next((i for i, t in enumerate(generated) if t in reader.stops), len(generated))
    return reader.tokenizer.decode(generated[:end]).strip()


def run(folder):
    hw = json.loads((folder / "hardware-gate.json").read_bytes())
    if hw["pass"] and json.loads((folder / "binding-gate.json").read_bytes())["pass"]:
        raise ValueError("Both preflight gates passed; KV fallback is ineligible")
    reader = Reader("cuda")
    engine = DecodeGraph(reader, torch.zeros((1, 1536), dtype=torch.long, device="cuda"))
    before = reader.fingerprint()
    # A single block starts at position zero in both arms. With no cross-block
    # approximation, cached and eager decoding must agree on this control.
    fixture = reader.tokenizer.encode(
        " Blue is the recorded color." * 40, add_special_tokens=False
    )[:128]
    query = reader.tokenizer.encode(" What is the recorded color?", add_special_tokens=False)
    control, used = cache_blocks(reader, fixture)
    assert used == 128
    cached = decode(engine, query, control)
    native = decode(engine, fixture + query, None)
    ids = torch.tensor([fixture + query], device="cuda")
    with torch.inference_mode():
        eager = reader.decoder.generate(
            input_ids=ids, do_sample=False, max_new_tokens=12, pad_token_id=reader.pad
        )[0, len(fixture) + len(query) :].tolist()
    end = next((i for i, t in enumerate(eager) if t in reader.stops), len(eager))
    expected = reader.tokenizer.decode(eager[:end]).strip()
    if not (cached == native == expected):
        raise ValueError(f"Single-block control differs: {cached!r}, {native!r}, {expected!r}")
    rows = []
    with gzip.open(folder / "kv-paired.jsonl.gz", "wt", encoding="utf-8") as file:
        for seed in SEEDS:
            for passage in long_passages(reader.tokenizer, seed, 1024):
                prompt = reader.tokenizer.apply_chat_template(
                    [
                        {
                            "role": "user",
                            "content": passage["text"]
                            + "\n"
                            + passage["question"]
                            + " Reply with only the place name.",
                        }
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                tokens = reader.tokenizer.encode(prompt, add_special_tokens=False)
                if len(tokens) + 12 > 1600:
                    raise ValueError("Prompt exceeds measured static cache capacity")
                # Cache only whole evidence blocks. Recompute the final >=128 tokens
                # and the full question with cross-block attention at query time.
                evidence_end = len(
                    reader.tokenizer.encode(
                        prompt.split(passage["question"])[0], add_special_tokens=False
                    )
                )
                start = clock()
                blocks, n = cache_blocks(reader, tokens[: evidence_end - 128])
                ingestion = clock() - start
                size = 4 * n + sum(t.numel() * t.element_size() for pair in blocks for t in pair)
                if size > 256 * 2**20:
                    raise ValueError("Per-passage cache exceeds the 256 MiB admission limit")
                row = {
                    "seed": seed,
                    "item": passage["id"],
                    "answer": passage["answer"],
                    "cache_bytes": size,
                    "text_bytes": len(passage["text"].encode("utf-8")),
                    "prefix_tokens": n,
                    "ingest_s": ingestion,
                    "prompt_tokens": len(tokens),
                }
                for arm in ("text", "kv") if passage["id"] % 2 else ("kv", "text"):
                    start = clock()
                    row[arm] = decode(
                        engine,
                        tokens[n:] if arm == "kv" else tokens,
                        blocks if arm == "kv" else None,
                        tokens[:n] if arm == "kv" else (),
                    )
                    row[arm + "_s"] = clock() - start
                rows.append(row)
                file.write(json.dumps(row) + "\n")
                if len(rows) % 32 == 0:
                    file.flush()
                    print(f"Completed {len(rows)}/768 paired queries", flush=True)
    assert before == reader.fingerprint()
    scores = {
        arm: np.array([r[arm].casefold() == r["answer"].casefold() for r in rows]).reshape(3, 256).T
        for arm in ("text", "kv")
    }
    ratio = np.quantile([r["kv_s"] for r in rows], 0.95) / np.quantile(
        [r["text_s"] for r in rows], 0.95
    )
    saved = float(np.mean([r["text_s"] - r["kv_s"] for r in rows]))
    mean_ingest = float(np.mean([r["ingest_s"] for r in rows]))
    write_json(
        folder / "kv.json",
        {
            "n": len(rows),
            "seeds": SEEDS,
            "decoder_sha256": before,
            "single_block_parity": True,
            "full_exact": float(scores["text"].mean()),
            "kv_exact": float(scores["kv"].mean()),
            "paired": paired_interval(scores["kv"], scores["text"]),
            "p95_ratio": float(ratio),
            "max_cache_bytes": max(r["cache_bytes"] for r in rows),
            "cache_to_text_bytes": sum(r["cache_bytes"] for r in rows)
            / sum(r["text_bytes"] for r in rows),
            "mean_ingest_s": mean_ingest,
            "mean_latency_break_even_reuses": int(np.ceil(mean_ingest / saved))
            if saved > 0
            else None,
            "gate": bool(
                scores["text"].mean() > 0
                and scores["kv"].mean() >= 0.95 * scores["text"].mean()
                and ratio <= 0.65
            ),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    run(p.parse_args().folder)
