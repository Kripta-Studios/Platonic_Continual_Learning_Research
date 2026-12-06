"""Gated query-conditioned 16-slot reader for frozen contextual token memories."""

import argparse
import gc
import gzip
import json
import random
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .binding_data import examples
from .hardware_gate import sparse_loss
from .models import Encoder
from .oaks_pilot import ROOT, accepted, load_worlds, read
from .protocol import SEEDS
from .reader import Reader, checkpoint_identity, derange, write_json
from .reader_gate import score_answer
from .stream import digest


class QCAM(nn.Module):
    def __init__(self, output, width=768):
        super().__init__()
        self.slots = nn.Parameter(torch.randn(16, width) * 0.02)
        self.token = nn.Linear(128, width)
        self.query_attention = nn.MultiheadAttention(width, 8, batch_first=True)
        self.memory_attention = nn.MultiheadAttention(width, 8, batch_first=True)
        self.query_mlp = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.output = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, output),
        )

    def forward(self, query, memory, query_pad, memory_pad):
        q, m = self.token(query), self.token(memory)
        slots = self.slots.expand(len(q), -1, -1)
        slots = (
            slots
            + self.query_attention(slots, q, q, key_padding_mask=query_pad, need_weights=False)[0]
        )
        slots = slots + self.query_mlp(slots)
        context = self.memory_attention(
            slots, m, m, key_padding_mask=memory_pad, need_weights=False
        )[0]
        return self.output(slots + context)


def raw_probe():
    worlds = load_worlds(Path("runs/external/oaks-b.json"))
    rows = []
    for r in read(ROOT / "manifest.json")["test"]:
        if r["family"] == "simple_facts" and r["cohort"] == "changed":
            world = worlds[r["stream"]]["data"]
            rows.append(
                {
                    "question": r["question"],
                    "statement": world["chunks"][str(r["tick"])],
                    "aliases": world["qas"][r["question"]]["chunk_to_answer"][str(r["tick"])],
                    "item": r["qid"],
                    "answer": "",
                }
            )
    return rows


def encode_data(encoder, projection, rows):
    texts = sorted({row[k] for row in rows for k in ("question", "statement")})
    chunks = {}
    for text in texts:
        words = text.split()
        chunks[text] = [" ".join(words[i : i + 96]) for i in range(0, len(words), 96)]
    unique = sorted(
        {part for parts in chunks.values() for part in parts}, key=lambda p: (len(p), p)
    )
    states = dict(zip(unique, encoder.token_states(unique, projection, batch_size=32), strict=True))
    return {t: torch.cat([states[part] for part in parts]) for t, parts in chunks.items()}


def pack(states, rows, key):
    tensors = [states[r[key]] for r in rows]
    data = pad_sequence(tensors, batch_first=True).cuda().float()
    sizes = torch.tensor([len(t) for t in tensors], device=data.device)
    return data, torch.arange(data.size(1), device=data.device)[None, :] >= sizes[:, None]


def prefix(model, states, rows):
    query, qpad = pack(states, rows, "question")
    memory, mpad = pack(states, rows, "statement")
    return model(query, memory, qpad, mpad)


def training_loss(reader, rows, slots):
    x, mask, labels = reader.batch(rows, "latent", slots, training=True)
    position = (mask.cumsum(1) - 1).clamp_min(0)
    hidden = reader.decoder.model(
        inputs_embeds=x, attention_mask=mask, position_ids=position, use_cache=False
    ).last_hidden_state
    valid = labels[:, 1:] != -100
    return sparse_loss(reader, hidden[:, :-1][valid], labels[:, 1:][valid])


@torch.inference_mode()
def predict(model, reader, states, rows, arm, batch_size=16):
    out = []
    donors = derange(rows, random.Random(7)) if arm in ("shuffled", "deranged") else None
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        if arm in ("text", "empty"):
            generations = reader.generate(chunk, arm)
        else:
            sources = [rows[j] for j in donors[i:i+len(chunk)]] if donors is not None else chunk
            slots = prefix(model, states, sources)
            generations = reader.generate(chunk, "latent", nn.Identity(), slots)
        for r, g in zip(chunk, generations, strict=True):
            score = score_answer(g["completion"], r["answer"])
            prediction = score["prediction"]
            correct = (
                accepted(prediction, r["aliases"]) if "aliases" in r else score["correct_casefold"]
            )
            out.append(
                {
                    "item": r["item"],
                    "swapped": r.get("swapped"),
                    **score,
                    "completion": g["completion"],
                    "answer": r.get("aliases", r["answer"]),
                    "correct": correct,
                }
            )
    return out


def run(folder, work):
    if not read(folder / "hardware-gate.json")["pass"]:
        raise ValueError("Q-CAM requires the hardware gate")
    cap = int(7.5 * 2**30)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(cap, free * 0.95) / total)
    train, test = examples("train", 1024, 7051), examples("test", 256, 17021)
    probe = raw_probe()
    work.mkdir(parents=True, exist_ok=True)
    projection = torch.linalg.qr(
        torch.randn(768, 128, generator=torch.Generator().manual_seed(7))
    ).Q
    cache = work / (
        "states-"
        + digest([train, test, probe, checkpoint_identity("mpnet"), "ortho-7-128-word96"])
        + ".pt"
    )
    if cache.exists():
        states = torch.load(cache, weights_only=True)
    else:
        encoder = Encoder("mpnet", max_length=512)
        states = encode_data(encoder, projection, train + test + probe)
        del encoder
        torch.save(states, cache.with_suffix(".tmp"))
        cache.with_suffix(".tmp").replace(cache)
    gc.collect()
    torch.cuda.empty_cache()
    reader = Reader("cuda")
    before = reader.fingerprint()
    reader.decoder.gradient_checkpointing_enable({"use_reentrant": False})
    work.mkdir(parents=True, exist_ok=True)
    report = {
        "seeds": {},
        "decoder_sha256": before,
        "updates": 200,
        "learning_rate": 0.0003,
        "items": 256,
        "source_protocol": "docs/PHASE2_BINDING_PROTOCOL.md",
    }
    with gzip.open(folder / "binding-paired.jsonl.gz", "wt", encoding="utf-8") as file:
        for seed in SEEDS:
            torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(seed)
            model = QCAM(reader.embeddings.embedding_dim).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
            rng = torch.Generator().manual_seed(seed)
            losses = []
            reader.decoder.train()
            for step in range(200):
                group = [train[i] for i in torch.randint(len(train), (8,), generator=rng).tolist()]
                opt.zero_grad(set_to_none=True)
                slots = prefix(model, states, group)
                loss = training_loss(reader, group, slots)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                losses.append(loss.item())
                if (step + 1) % 50 == 0:
                    print(f"Seed {seed}, update {step + 1}, loss {losses[-1]:.3f}", flush=True)
            train_peak = torch.cuda.max_memory_reserved()
            if train_peak > cap:
                raise ValueError("Q-CAM training exceeded the reserved memory cap")
            model.eval()
            reader.decoder.eval()
            torch.save(model.state_dict(), work / f"binding-{seed}.pt")
            cell = {
                "train_peak_reserved": train_peak,
                "losses": losses,
                "trainable_parameters": sum(p.numel() for p in model.parameters()),
            }
            for arm in ("latent", "shuffled", "raw_oaks", "text"):
                if arm == "text" and seed != SEEDS[0]:
                    continue
                rows = predict(model, reader, states, probe if arm == "raw_oaks" else test, arm)
                cell[arm] = {"n": len(rows), "exact": sum(r["correct"] for r in rows)}
                if arm == "latent":
                    cell[arm]["swapped_exact"] = sum(r["correct"] for r in rows if r["swapped"])
                    cell[arm]["both_exact"] = sum(
                        a["correct"] and b["correct"] for a, b in zip(rows[::2], rows[1::2])
                    )
                for r in rows:
                    file.write(json.dumps(dict(**r, seed=seed, arm=arm)) + "\n")
            report["seeds"][str(seed)] = cell
            print(f"Seed {seed} binding {cell['latent']}", flush=True)
            del model, opt, loss, slots
            gc.collect()
            torch.cuda.empty_cache()
    assert before == reader.fingerprint()
    report["pass"] = all(
        s["latent"]["exact"] / 512 >= 0.80 and s["latent"]["swapped_exact"] / 256 >= 0.85
        for s in report["seeds"].values()
    )
    write_json(folder / "binding-gate.json", report)


if __name__ == "__main__":
    if any(flag in sys.argv for flag in ("--ep32", "--ep33", "--v2")):
        from .qcam_v2 import main
        main()
        sys.exit(0)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--work", type=Path, default=Path("runs/phase2-qcam"))
    torch.set_num_threads(2)
    args = p.parse_args()
    run(args.folder, args.work)
