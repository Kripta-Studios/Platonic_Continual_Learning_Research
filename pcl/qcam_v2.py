"""Token-preserving MPNet memory writes and the gated two-block Q-CAM adapter."""

import argparse
import gc
import gzip
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .binding_data import examples
from .breakeven import StageBudget
from .hardware import vram_cap
from .models import Encoder
from .protocol import SEEDS
from .reader import Projector, Reader, checkpoint_identity, fingerprint, write_json
from .reader_gate import passages, selective_text


def windows(length, size=448, stride=64):
    """Emit window/retained-interior boundaries. Split overlapping context at its midpoint."""
    if length <= 0 or not 1 <= stride <= size <= 510:
        raise ValueError("Invalid token window")
    starts = [0]
    while starts[-1] + size < length:
        starts.append(starts[-1] + stride)
    stops = [min(start + size, length) for start in starts]
    cuts = [0, *((a + b) // 2 for a, b in zip(stops[:-1], starts[1:])), length]
    return list(zip(starts, stops, cuts[:-1], cuts[1:], strict=True))


def global_pe(length, width, device):
    positions = torch.arange(length, device=device)[:, None]
    rate = torch.exp(
        torch.arange(0, width, 2, device=device) * (-math.log(10000) / width)
    )
    phase = positions * rate
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)


def pack_states(states, text, fmt="int8"):
    if states.ndim != 2 or states.shape[1] != 128 or not torch.isfinite(states).all():
        raise ValueError("Expected finite 128d token states")
    states = states.detach().float().cpu()
    if fmt == "bf16":
        data = states.bfloat16().view(torch.uint8)
    elif fmt == "int8":
        scales = (states.abs().amax(1, keepdim=True) / 127).clamp_min(2**-24).half()
        if not torch.isfinite(scales).all():
            raise ValueError("FP16 quantization scale overflow")
        quantized = (states / scales.float()).round().clamp(-127, 127).to(torch.int8)
        data = torch.cat((quantized.view(torch.uint8), scales.view(torch.uint8)), dim=1)
    else:
        raise ValueError(fmt)
    payload = data.contiguous().numpy().tobytes()
    if len(payload) > 64 * len(text.encode("utf-8")):
        raise ValueError("128d payload exceeds 64 times UTF-8 bytes")
    return payload


def unpack_states(payload, fmt="int8"):
    data = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    if fmt == "bf16":
        return data.view(torch.bfloat16).reshape(-1, 128).float()
    if fmt != "int8":
        raise ValueError(fmt)
    rows = data.reshape(-1, 130)
    return rows[:, :128].view(torch.int8).float() * rows[:, 128:].contiguous().view(
        torch.float16
    )


@torch.inference_mode()
def contextual(encoder, text):
    tok = encoder.tokenizer
    ids = tok.encode(text, add_special_tokens=False)
    plan = windows(len(ids))
    pieces = []
    for i in range(0, len(plan), 8):
        batch = plan[i : i + 8]
        inputs = [
            [tok.cls_token_id, *ids[a:b], tok.sep_token_id] for a, b, _, _ in batch
        ]
        padded = tok.pad({"input_ids": inputs}, padding=True, return_tensors="pt").to(
            encoder.device
        )
        hidden = encoder.model(**padded).last_hidden_state
        for row, (a, _, low, high) in zip(hidden, batch, strict=True):
            pieces.append(row[1 + low - a : 1 + high - a].detach().cpu())
    return torch.cat(pieces)


class MemoryBank:
    def __init__(self, encoder, calibration, folder, basis=None):
        self.encoder = encoder
        # Fit PCA only on pre-switch training evidence, never on a test query or passage.
        if basis is None:
            sample = torch.cat(
                [contextual(encoder, r["statement"]) for r in calibration[:256]]
            ).float()
            self.mean = sample.mean(0)
            _, _, vh = torch.linalg.svd(sample - self.mean, full_matrices=False)
            self.axes = vh[:128].T.contiguous()
        else:
            self.mean, self.axes = basis
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.pca_id = hashlib.sha256(
            self.mean.numpy().tobytes() + self.axes.numpy().tobytes()
        ).hexdigest()
        self.payload_bytes = {}
        self.paths = {}
        self.pooled = {}

    def write(self, text):
        if text in self.paths:
            return
        states = contextual(self.encoder, text).float()
        projected = (states - self.mean) @ self.axes
        # Pooled baseline is ingested separately; never included in the Q-CAM payload.
        self.pooled[text] = F.normalize(states.mean(0), dim=0)
        payload = pack_states(projected, text)
        key = hashlib.sha256((self.pca_id + text).encode()).hexdigest()
        path = self.folder / (key + ".bin")
        path.write_bytes(payload)
        self.payload_bytes[text] = len(payload)
        self.paths[text] = path

    def __getitem__(self, text):
        return unpack_states(self.paths[text].read_bytes())


class MemoryBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, 8, batch_first=True)
        self.mem_attn = nn.MultiheadAttention(width, 8, batch_first=True)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.ffn = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, slots, memory, mpad):
        x = self.norms[0](slots)
        slots = slots + self.self_attn(x, x, x, need_weights=False)[0]
        slots = (
            slots
            + self.mem_attn(
                self.norms[1](slots),
                memory,
                memory,
                key_padding_mask=mpad,
                need_weights=False,
            )[0]
        )
        return slots + self.ffn(self.norms[2](slots))


class QCAMv2(nn.Module):
    def __init__(self, output, target_rms, width=256):
        super().__init__()
        self.token = nn.Linear(128, width)
        self.slots = nn.Parameter(torch.randn(16, width) * 0.02)
        self.query = nn.MultiheadAttention(width, 8, batch_first=True)
        self.blocks = nn.ModuleList(MemoryBlock(width) for _ in range(2))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, output))
        self.gate_logit = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        self.register_buffer("rms", torch.as_tensor(target_rms).detach().float())

    def forward(self, q, m, qpad, mpad):
        q, m = self.token(q), self.token(m)
        q = q + global_pe(q.shape[1], q.shape[2], q.device)
        m = m + global_pe(m.shape[1], m.shape[2], m.device)
        slots = self.slots.expand(len(q), -1, -1)
        initial = (
            slots
            + self.query(slots, q, q, key_padding_mask=qpad, need_weights=False)[0]
        )
        slots = initial
        for block in self.blocks:
            slots = block(slots, m, mpad)
        x = self.head(initial + self.gate_logit.sigmoid() * (slots - initial))
        return (
            x * self.rms / x.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        )


def lr_at(step):
    if step <= 100:
        return 3e-4 * step / 100
    return 1e-5 + (3e-4 - 1e-5) * (1 + math.cos(math.pi * (step - 100) / 1400)) / 2


def fit_adapter(model, reader, bank, rows, seed, budget, pooled=False):
    from .qcam import prefix, training_loss

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = random.Random(seed)
    reader.decoder.gradient_checkpointing_enable({"use_reentrant": False})
    reader.decoder.train()
    try:
        for step in range(1, 1501):
            batch = rng.choices(rows, k=16)
            opt.param_groups[0]["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            slots = (
                model(
                    torch.stack([bank.pooled[r["statement"]] for r in batch]).to(
                        reader.device
                    )
                )
                if pooled
                else prefix(model, bank, batch)
            )
            training_loss(reader, batch, slots).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            budget.advance()
    finally:
        reader.decoder.eval()
    return model.eval()


def comparisons(items):
    from scripts.verify_phase3 import audit_contrasts

    records = []
    for regime, control in (("A", "deranged"), ("B", "pooled")):
        by_item = {}
        for r in items:
            if r["regime"] == regime and r["arm"] in ("latent", control):
                by_item.setdefault((r["item"], r["seed"], r["arm"]), []).append(
                    int(r["correct"])
                )
        for (item, seed, arm), hits in by_item.items():
            if arm != "latent":
                continue
            other = by_item[item, seed, control]
            reduce = all if regime == "A" else np.mean
            records.append(
                dict(
                    contrast="Q1" if regime == "A" else "Q2",
                    stratum=regime,
                    item=item,
                    seed=seed,
                    treatment=float(reduce(hits)),
                    control=float(reduce(other)),
                )
            )
    scores = audit_contrasts(records)
    return scores["Q1"], scores["Q2"]


def holm_contrasts(diffs):
    rng = np.random.default_rng(7)
    results = []
    for diff in diffs:
        diff = np.asarray(diff)
        samples = rng.choice(diff, (10000, len(diff))).mean(axis=1)
        p = (1 + np.sum(abs(samples - diff.mean()) >= abs(diff.mean()))) / 10001
        results.append(
            dict(
                difference=float(diff.mean()),
                p=float(p),
                ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
            )
        )
    order = np.argsort([r["p"] for r in results])
    prev = 0.0
    for j, k in enumerate(order):
        prev = min(1.0, max(prev, (len(order) - j) * results[k]["p"]))
        results[k]["p_holm"] = prev
    return results


def release():
    gc.collect()
    torch.cuda.empty_cache()


def admit(out, decoder, ep33):
    from .breakeven import require_engineering_gate
    from scripts.verify_phase3 import check_system_integrity, verify_reader0

    require_engineering_gate(out)
    hardware = json.loads((out / "sys0-breakeven.json").read_bytes())
    if not check_system_integrity(hardware):
        raise ValueError("G-SYS-0-integrity did not pass")
    verify_reader0(out, hardware)
    reader_gate = json.loads((out / "reader0-ep31.json").read_bytes())
    if (
        reader_gate["target_decoder"] != decoder
        or not reader_gate["target_decoder_ghw_pass"]
    ):
        raise ValueError(
            "Reader capacity and single-cache hardware gates must pass for this decoder"
        )
    if not any(
        r["decoder"] == decoder
        and r["dataset"] == "binding"
        and r["arm"] == "text"
        and not r["thinking"]
        and r["accuracy"] >= 0.8
        for r in reader_gate["cells"]
    ):
        raise ValueError("Direct binding text floor below 80%")
    if ep33 and not verify_qcam(out)["E-P3-2"]:
        raise ValueError("E-P3-2 must pass before LongStream")
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(
        min(vram_cap(decoder), free * 0.95) / total
    )


def run_binding(out, work, decoder):
    from .qcam import predict
    from .reader_gate import score_answer

    items, cells, provenance = [], [], []
    budget = StageBudget("ep32", 2.0, 2 * len(SEEDS) * 2 * 1500)
    work.mkdir(parents=True, exist_ok=True)
    for regime in ("A", "B"):
        train = examples("train", 1024, 7051, regime)
        test = examples("test", 256, 17021, regime)
        encoder = Encoder("mpnet", max_length=512)
        enc_before = fingerprint(encoder.model)
        bank = MemoryBank(encoder, train, work / "memory")
        for r in train + test:
            for k in ("question", "statement"):
                bank.write(r[k])
        encoder_sha = checkpoint_identity("mpnet")
        enc_after = fingerprint(encoder.model)
        if enc_before != enc_after:
            raise RuntimeError("Encoder changed during ingestion")
        bank.encoder = None
        del encoder
        release()
        reader = Reader("cuda", decoder)
        before = reader.fingerprint()
        for seed in SEEDS:
            torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(seed)
            rms = reader.embeddings.weight.detach().float().square().mean().sqrt()
            model = QCAMv2(reader.embeddings.embedding_dim, rms).to(reader.device)
            model = fit_adapter(model, reader, bank, train, seed, budget)
            torch.save(
                dict(
                    model=model.state_dict(),
                    pca_mean=bank.mean,
                    pca_axes=bank.axes,
                    decoder_sha256=before,
                ),
                work / f"qcam-{regime}-{seed}.pt",
            )
            seed_rows = []
            for arm in ("latent", "deranged", "text", "empty"):
                pred = predict(model, reader, bank, test, arm)
                seed_rows.extend(
                    dict(r, seed=seed, regime=regime, arm=arm) for r in pred
                )
            del model
            release()
            torch.manual_seed(seed)
            projector = Projector(768, reader.embeddings.embedding_dim).to(
                reader.device
            )
            pooled = fit_adapter(
                projector, reader, bank, train, seed, budget, pooled=True
            )
            vecs = torch.stack([bank.pooled[r["statement"]] for r in test]).to(
                reader.device
            )
            for r, g in zip(
                test,
                reader.generate(test, "latent", pooled, vecs, batch_size=16),
                strict=True,
            ):
                score = score_answer(g["completion"], r["answer"])
                seed_rows.append(
                    dict(
                        item=r["item"],
                        swapped=r["swapped"],
                        **score,
                        correct=score["correct_casefold"],
                        completion=g["completion"],
                        answer=r["answer"],
                        seed=seed,
                        regime=regime,
                        arm="pooled",
                    )
                )
            for entry in seed_rows:
                row = test[entry["item"] * 2 + entry["swapped"]]
                entry.update(
                    payload_bytes=bank.payload_bytes[row["statement"]],
                    text_bytes=len(row["statement"].encode("utf-8")),
                )
            items.extend(seed_rows)
            hits = [r["correct"] for r in seed_rows if r["arm"] == "latent"]
            both = float(np.mean(np.array(hits).reshape(-1, 2).all(1)))
            exact, swapped = float(np.mean(hits)), float(np.mean(hits[1::2]))
            peak = torch.cuda.max_memory_reserved()
            if peak > vram_cap(decoder):
                raise RuntimeError("Q-CAM training exceeded decoder VRAM limit")
            cells.append(
                dict(
                    regime=regime,
                    seed=seed,
                    exact=exact,
                    swapped=swapped,
                    both=both,
                    peak_reserved_bytes=peak,
                    passes=both >= 0.85
                    if regime == "A"
                    else exact >= 0.8 and swapped >= 0.85,
                )
            )
            del pooled, projector, vecs
            release()
        after = reader.fingerprint()
        provenance.append(
            dict(
                regime=regime,
                encoder_sha256=enc_before,
                encoder_after_sha256=enc_after,
                decoder_sha256=before,
                decoder_after_sha256=after,
            )
        )
        if after != before:
            raise RuntimeError("Decoder changed during adapter fitting")
        del reader, bank
        release()
    with gzip.open(out / "qcam-v2.jsonl.gz", "wt", encoding="utf-8") as file:
        for r in items:
            file.write(json.dumps(r) + "\n")
    c1, c2 = comparisons(items)
    passed = (
        all(c["passes"] for c in cells)
        and c1["difference"] >= 0.60
        and c2["difference"] >= 0.20
    )
    write_json(
        out / "qcam-v2.json",
        {
            "pass": bool(passed and max(c1["p_holm"], c2["p_holm"]) < 0.05),
            "cells": cells,
            "C_Q1": c1,
            "C_Q2": c2,
            "decoder": decoder,
            "decoder_sha256": before,
            "encoder": encoder_sha,
            "provenance": provenance,
        },
    )


def longstream_batches(hardware, decoder):
    """Batch sizes eligible for the four-token LongStream-2048 latency test."""
    batches = sorted(c["batch"] for c in hardware["models"][decoder]["cells"]
                     if c["length"] == 2048 and c["output"] == 4 and c["passes"])
    if not batches:
        raise ValueError("No qualified LongStream-2048, T=4 latency cell")
    return tuple(batches)


def run_longstream(out, work, decoder):
    from .qcam import prefix
    from .reader import derange
    from .reader_gate import score_answer
    from transformers import AutoTokenizer
    from .models import checkpoint

    hardware = json.loads((out / "sys0-breakeven.json").read_bytes())
    batches = longstream_batches(hardware, decoder)
    reader0 = json.loads((out / "reader0-ep31.json").read_bytes())
    if reader0["thinking"]:
        raise ValueError("The qualified T=4 latency test cannot evaluate the thinking baseline")
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint(decoder), local_files_only=True
    )
    selective_profile = max(
        (
            r
            for r in reader0["cells"]
            if r["decoder"] == decoder
            and r["dataset"] == "longstream-2048"
            and r["thinking"] == reader0["thinking"]
            and r["arm"].startswith("selective-")
        ),
        key=lambda r: (r["support_recall"], -r["p95_s"]),
    )
    selective_budget = int(selective_profile["arm"].split("-")[1])
    cells, provenance, deltas = [], [], {size: [[], []] for size in batches}
    budget = StageBudget("ep33", 3.0, len(SEEDS) * len(batches) * 256)
    with gzip.open(out / "qcam-longstream.jsonl.gz", "xt", encoding="utf-8") as file:
        for seed in SEEDS:
            rows = list(passages(tokenizer, seed, 2048))
            donors = derange(rows, random.Random(seed))
            state = torch.load(
                work / f"qcam-B-{seed}.pt", weights_only=True, map_location="cpu"
            )
            encoder = Encoder("mpnet", max_length=512)
            enc_before = fingerprint(encoder.model)
            bank = MemoryBank(
                encoder, None, work / "memory", (state["pca_mean"], state["pca_axes"])
            )
            ingestion = []
            for r in rows:
                start = time.perf_counter()
                bank.write(r["statement"])
                ingestion.append(time.perf_counter() - start)
                bank.write(r["question"])
            ratio = sum(bank.payload_bytes[r["statement"]] for r in rows) / sum(
                len(r["statement"].encode("utf-8")) for r in rows
            )
            enc_after = fingerprint(encoder.model)
            if enc_before != enc_after:
                raise RuntimeError("Encoder changed during LongStream writes")
            bank.encoder = None
            del encoder
            release()
            reader = Reader("cuda", decoder)
            if state["decoder_sha256"] != reader.fingerprint():
                raise RuntimeError("Checkpoint changed after E-P3-2")
            model = (
                QCAMv2(reader.embeddings.embedding_dim, 1.0).to(reader.device).eval()
            )
            model.load_state_dict(state["model"])
            for size in batches:
                torch.cuda.reset_peak_memory_stats()
                latency = {
                    arm: [] for arm in ("latent", "deranged", "text", "selective")
                }
                hits = {arm: [] for arm in latency}
                rng = random.Random(seed)
                for i in range(0, len(rows), size):
                    chunk = rows[i : i + size]
                    order = list(latency)
                    rng.shuffle(order)
                    for arm in order:
                        reader.thinking = (
                            arm in ("selective", "text") and reader0["thinking"]
                        )
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        with torch.inference_mode():
                            if arm in ("latent", "deranged"):
                                source = (
                                    [rows[j] for j in donors[i : i + size]]
                                    if arm == "deranged"
                                    else chunk
                                )
                                slots = prefix(model, bank, source)
                                generation_args = (chunk, "latent", nn.Identity(), slots)
                            else:
                                evidence = (
                                    [
                                        dict(
                                            r,
                                            statement=selective_text(
                                                r, tokenizer, selective_budget
                                            ),
                                        )
                                        for r in chunk
                                    ]
                                    if arm == "selective"
                                    else chunk
                                )
                                generation_args = (evidence, "text")
                            timed = reader.generate(
                                *generation_args, batch_size=size, fixed_output_tokens=4
                            )
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - start
                        latency[arm].append(elapsed)
                        # The latency probe cannot shorten the registered accuracy completion.
                        gens = (reader.generate(*generation_args, batch_size=size)
                                if any(g["truncated"] for g in timed) else timed)
                        for r, g, probe in zip(chunk, gens, timed, strict=True):
                            score = score_answer(
                                g["completion"], r["answer"], reader.thinking
                            )
                            hits[arm].append(int(score["correct_casefold"]))
                            file.write(
                                json.dumps(
                                    dict(
                                        item=r["item"],
                                        seed=seed,
                                        arm=arm,
                                        batch=size,
                                        latency_token_ids=probe["generated_ids"],
                                        answer=r["answer"],
                                        completion=g["completion"],
                                        **score,
                                        seconds=elapsed,
                                        thinking=reader.thinking,
                                        trial=i // size,
                                        payload_bytes=bank.payload_bytes[
                                            r["statement"]
                                        ],
                                        text_bytes=len(r["statement"].encode("utf-8")),
                                    )
                                )
                                + "\n"
                            )
                    budget.advance(size)
                p95 = {arm: float(np.quantile(t, 0.95)) for arm, t in latency.items()}
                drift = {
                    arm: float(np.median(t[20:30]) / np.median(t[:10]))
                    for arm, t in latency.items()
                }
                accuracy = {arm: float(np.mean(x)) for arm, x in hits.items()}
                peak = torch.cuda.max_memory_reserved()
                qa = accuracy["latent"]
                ok = (
                    qa >= 0.8
                    and qa >= 0.95 * accuracy["selective"]
                    and qa >= accuracy["deranged"] + 0.50
                    and p95["latent"] <= min(0.55 * p95["text"], p95["selective"])
                    and max(drift.values()) <= 1.15
                    and ratio <= 64
                    and peak <= vram_cap(decoder)
                )
                reuses = {}
                for arm in ("text", "selective"):
                    saving = np.mean(latency[arm]) - np.mean(latency["latent"])
                    reuses[arm] = (
                        math.ceil(np.mean(ingestion) * size / saving)
                        if saving > 0
                        else None
                    )
                cells.append(
                    dict(
                        seed=seed,
                        batch=size,
                        length=2048,
                        output=4,
                        p95_s=p95,
                        latency_s=latency,
                        drift=drift,
                        accuracy=accuracy,
                        peak_reserved_bytes=peak,
                        payload_ratio=ratio,
                        passes=ok,
                        break_even_reuses=reuses,
                    )
                )
                deltas[size][0].append(np.subtract(hits["latent"], hits["deranged"]))
                deltas[size][1].append(
                    np.minimum(np.array(latency["text"]) * 0.55, latency["selective"])
                    - np.array(latency["latent"])
                )
            after = reader.fingerprint()
            provenance.append(
                dict(
                    seed=seed,
                    encoder_sha256=enc_before,
                    encoder_after_sha256=enc_after,
                    decoder_sha256=state["decoder_sha256"],
                    decoder_after_sha256=after,
                )
            )
            if after != state["decoder_sha256"]:
                raise RuntimeError("Decoder changed during LongStream evaluation")
            del reader, model, bank
            release()
    tests = {
        size: holm_contrasts([np.mean(group, axis=0) for group in comparisons])
        for size, comparisons in deltas.items()
    }
    passed = any(
        all(c["passes"] for c in cells if c["batch"] == size)
        and all(x["p_holm"] < 0.05 for x in tests[size])
        for size in batches
    )
    write_json(
        out / "qcam-longstream.json",
        {
            "cells": cells,
            "tests": tests,
            "pass": passed,
            "decoder": decoder,
            "provenance": provenance,
            "selective_ktok": selective_budget,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ep32", action="store_true")
    mode.add_argument("--ep33", action="store_true")
    mode.add_argument("--v2", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("runs/phase3-qcam"))
    parser.add_argument(
        "--decoder", choices=["qwen", "qwen17", "qwen3-0.6b", "qwen3-1.7b"]
    )
    parser.add_argument("--dim", type=int, choices=[128], default=128)
    parser.add_argument("--window", type=int, choices=[448], default=448)
    parser.add_argument("--stride", type=int, choices=[64], default=64)
    parser.add_argument("--steps", type=int, choices=[1500], default=1500)
    parser.add_argument("--seeds", nargs="+", default=["7", "17", "29"])
    parser.add_argument("--regimes", choices=["A,B"], default="A,B")
    parser.add_argument("--length", "--eval-longstream", type=int, choices=[2048])
    parser.add_argument("--batches", choices=["1", "4", "1,4"])
    parser.add_argument("--repetitions", type=int, choices=[30])
    parser.add_argument("--compare-selective", action="store_true")
    args = parser.parse_args()
    if tuple(map(int, ",".join(args.seeds).split(","))) != SEEDS:
        parser.error("Expected seeds 7,17,29 in order")
    out = args.out
    if (
        not (out / "reader0-ep31.json").is_file()
        and (out.parent / "reader0-ep31.json").is_file()
    ):
        out = out.parent
    decoder = (
        args.decoder
        or json.loads((out / "reader0-ep31.json").read_bytes())["target_decoder"]
    )
    decoder = {"qwen3-0.6b": "qwen", "qwen3-1.7b": "qwen17"}.get(decoder, decoder)
    ep33 = args.ep33 or (args.v2 and args.length == 2048)
    if ep33 and args.batches:
        hardware = json.loads((out / "sys0-breakeven.json").read_bytes())
        if tuple(map(int, args.batches.split(","))) != longstream_batches(hardware, decoder):
            parser.error("--batches must match the hardware-qualified LongStream cells")
    admit(out, decoder, ep33)
    (run_longstream if ep33 else run_binding)(out, args.work, decoder)


def checked_report(folder, stem):
    from .reader_gate import score_answer

    report = json.loads((folder / (stem + ".json")).read_bytes())
    with gzip.open(folder / (stem + ".jsonl.gz"), "rt", encoding="utf-8") as file:
        items = [json.loads(line) for line in file]
    for r in items:
        score = score_answer(r["completion"], r["answer"], r.get("thinking", False))
        if (
            any(r[k] != v for k, v in score.items())
            or r.get("correct", score["correct_casefold"]) != score["correct_casefold"]
            or not 0 < r["payload_bytes"] <= 64 * r["text_bytes"]
            or r["payload_bytes"] % 130
        ):
            raise ValueError(f"{stem}: invalid per-item exactness or memory payload")
    for record in report["provenance"]:
        for part in ("encoder", "decoder"):
            digest = record[part + "_sha256"]
            if (
                len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or digest != record[part + "_after_sha256"]
            ):
                raise ValueError(f"Frozen {part} fingerprint mismatch")
    if any(
        not 0 < c["peak_reserved_bytes"] <= vram_cap(report["decoder"])
        for c in report["cells"]
    ):
        raise ValueError("Invalid memory telemetry")
    return report, items


def verify_qcam(folder):
    report, items = checked_report(folder, "qcam-v2")
    if [r["regime"] for r in report["provenance"]] != ["A", "B"]:
        raise ValueError("Incomplete regime provenance")
    key = lambda r: (r["regime"], r["seed"], r["arm"], r["item"], r["swapped"])
    by_id = {key(r): r for r in items}
    if len(items) != len(by_id) or len(items) != 2 * 3 * 5 * 512:
        raise ValueError("Incomplete or duplicated E-P3-2 panel")
    cells = {(c["regime"], c["seed"]): c for c in report["cells"]}
    if len(report["cells"]) != 6:
        raise ValueError("Invalid E-P3-2 cell count")
    for regime in ("A", "B"):
        for seed in SEEDS:
            for arm in ("latent", "deranged", "empty", "text", "pooled"):
                hits = np.array(
                    [
                        by_id[regime, seed, arm, item, swapped]["correct"]
                        for item in range(256)
                        for swapped in range(2)
                    ]
                ).reshape(256, 2)
                if arm == "latent":
                    cell = cells[regime, seed]
                    exact, swapped, both = (
                        hits.mean(),
                        hits[:, 1].mean(),
                        hits.all(1).mean(),
                    )
                    ok = (
                        both >= 0.85
                        if regime == "A"
                        else exact >= 0.8 and swapped >= 0.85
                    )
                    if [cell[k] for k in ("exact", "swapped", "both", "passes")] != [
                        exact,
                        swapped,
                        both,
                        ok,
                    ]:
                        raise ValueError("E-P3-2 aggregate mismatch")
    c1, c2 = comparisons(items)
    passed = (
        all(c["passes"] for c in cells.values())
        and c1["difference"] >= 0.60
        and c2["difference"] >= 0.20
        and max(c1["p_holm"], c2["p_holm"]) < 0.05
    )
    if report["pass"] != passed or report["C_Q1"] != c1 or report["C_Q2"] != c2:
        raise ValueError("E-P3-2 gate disagrees with paired outcomes")
    summary = {"E-P3-2": passed}
    if not (folder / "qcam-longstream.json").exists():
        return summary
    if not passed:
        raise ValueError("Ineligible E-P3-3 evidence")
    long, rows = checked_report(folder, "qcam-longstream")
    hardware = json.loads((folder / "sys0-breakeven.json").read_bytes())
    batches = longstream_batches(hardware, report["decoder"])
    reader0 = json.loads((folder / "reader0-ep31.json").read_bytes())
    if reader0["thinking"] or any(
        r["thinking"] or r["batch"] not in batches or len(r["latency_token_ids"]) != 4 for r in rows
    ) or any((c["length"], c["output"]) != (2048, 4) for c in long["cells"]):
        raise ValueError("Unqualified E-P3-3 latency cell")
    if long["decoder"] != report["decoder"] or [
        r["seed"] for r in long["provenance"]
    ] != list(SEEDS):
        raise ValueError("Unmatched LongStream decoder or seeds")
    frozen = {(r["encoder_sha256"], r["decoder_sha256"]) for r in report["provenance"]}
    if any(
        (r["encoder_sha256"], r["decoder_sha256"]) not in frozen
        for r in long["provenance"]
    ):
        raise ValueError("LongStream checkpoints differ from E-P3-2")
    key = lambda r: (r["seed"], r["batch"], r["arm"], r["item"])
    index = {key(r): r for r in rows}
    if (
        len(rows) != len(index)
        or len(rows) != len(SEEDS) * len(batches) * 4 * 256
        or len(long["cells"]) != len(SEEDS) * len(batches)
    ):
        raise ValueError("Incomplete or duplicated E-P3-3 panel")
    cells = {(r["seed"], r["batch"]): r for r in long["cells"]}
    any_pass = False
    for b in batches:
        qualities, latencies, eligible = [], [], True
        for seed in SEEDS:
            cell = cells[seed, b]
            latency, hits = {}, {}
            for arm in ("latent", "deranged", "selective", "text"):
                group = [index[seed, b, arm, i] for i in range(256)]
                hits[arm] = np.array(
                    [r["correct_casefold"] for r in group], dtype=float
                )
                times = np.array([r["seconds"] for r in group]).reshape(-1, b)
                ratio = sum(r["payload_bytes"] for r in group) / sum(
                    r["text_bytes"] for r in group
                )
                if (
                    not np.isfinite(times).all()
                    or times.min() <= 0
                    or not (times == times[:, [0]]).all()
                    or [r["trial"] for r in group] != [i // b for i in range(256)]
                    or ratio != cell["payload_ratio"]
                ):
                    raise ValueError("Invalid paired LongStream telemetry")
                latency[arm] = times[:, 0]
                drift = np.median(times[20:30, 0]) / np.median(times[:10, 0])
                if (
                    latency[arm].tolist() != cell["latency_s"][arm]
                    or drift != cell["drift"][arm]
                    or np.quantile(latency[arm], 0.95) != cell["p95_s"][arm]
                    or hits[arm].mean() != cell["accuracy"][arm]
                ):
                    raise ValueError("E-P3-3 aggregate mismatch")
            q = hits["latent"].mean()
            p95 = cell["p95_s"]
            ok = (
                q >= 0.80
                and q >= 0.95 * hits["selective"].mean()
                and q >= hits["deranged"].mean() + 0.50
                and p95["latent"] <= min(0.55 * p95["text"], p95["selective"])
                and max(cell["drift"].values()) <= 1.15
            )
            if cell["passes"] != ok:
                raise ValueError("E-P3-3 cell mismatch")
            qualities.append(hits["latent"] - hits["deranged"])
            latencies.append(
                np.minimum(0.55 * latency["text"], latency["selective"])
                - latency["latent"]
            )
            eligible &= ok
        tests = holm_contrasts([np.mean(qualities, axis=0), np.mean(latencies, axis=0)])
        if tests != long["tests"][str(b)]:
            raise ValueError("E-P3-3 multiple-comparison mismatch")
        any_pass |= bool(eligible and all(t["p_holm"] < 0.05 for t in tests))
    if any_pass != long["pass"]:
        raise ValueError("E-P3-3 gate mismatch")
    return {**summary, "E-P3-3": any_pass}
