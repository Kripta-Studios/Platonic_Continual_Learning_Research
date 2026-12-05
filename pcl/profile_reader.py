"""Measure single-query warm oracle latency and payload size on qualifying color readers."""
import argparse
import gc
import json
from pathlib import Path
import random
import statistics
import time

import torch

from .models import Encoder
from .reader import Projector, Reader, digest
from .temporal_reader import gate
from .transfer import records


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2", type=Path, default=Path("results/e2"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.e2 / "summary.json").read_text())
    arm = next((a for a in ("mpnet", "jepa") if a in summary["arms"] and gate(summary, a)), None)
    if not arm:
        parser.error("No qualifying reader for the color latency comparison")
    args.out.mkdir(exist_ok=False, parents=True)
    rows = records(1913, 64, False)
    start = sync()
    encoder = Encoder(arm)
    loaded = sync()
    cache = encoder.encode([r["statement"] for r in rows]).bfloat16()
    encoded = sync()
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    reader = Reader("cuda", summary.get("decoder_alias", "qwen"))
    projector = Projector(768, reader.embeddings.embedding_dim).cuda()
    path = args.e2 / f"{arm}-projector.pt"
    if digest(path) != summary["arms"][arm]["projector_sha256"]:
        raise ValueError("Unexpected reader weights")
    projector.load_checkpoint(path)
    projector.eval().requires_grad_(False)
    observations = []
    rng = random.Random(1993)
    with torch.inference_mode():
        for i, row in enumerate(rows):
            arms = ["text", "latent"]
            rng.shuffle(arms)
            for evidence in arms:
                # The timer includes prompt tokenization and compact CPU-to-GPU transfer.
                reader.parts_cache.clear()
                before = sync()
                values = cache[i:i + 1].float().cuda() if evidence == "latent" else None
                pred = reader.predict([row], evidence, projector if values is not None else None, values)[0]
                elapsed = sync() - before
                pre, tail, _ = reader.parts(row, evidence, False)
                observations.append({
                    "subject": row["subject"], "evidence": evidence, "answer": row["answer"],
                    "completion": pred["completion"], "correct": pred["correct"], "seconds": elapsed,
                    "input_positions": len(pre) + len(tail) + (8 if evidence == "latent" else 0),
                    "warmup": i < 4})
    groups = {name: [r for r in observations if r["evidence"] == name and not r["warmup"]]
              for name in ("text", "latent")}
    report = {"arm": arm, "seed": 1913, "batch": 1, "pairs": 60,
              "cold_encoder_load_s": loaded - start, "encoding_64_records_s": encoded - loaded,
              "stored_bf16_vector_bytes": cache.nelement() * cache.element_size(),
              "stored_statement_utf8_bytes": sum(len(r["statement"].encode()) for r in rows),
              "peak_reserved_process_bytes": torch.cuda.max_memory_reserved(),
              "reader_arms": {e: {"mean_s": statistics.mean(r["seconds"] for r in group),
                                   "median_s": statistics.median(r["seconds"] for r in group),
                                   "mean_positions": statistics.mean(r["input_positions"] for r in group),
                                   "exact": sum(r["correct"] for r in group)}
                              for e, group in groups.items()},
              "scope": "Warm frozen decoder, uncached prompt, oracle single record in host RAM. "
                       "Excludes on-disk indexing, retriever, training and network."}
    report["latency_ratio"] = report["reader_arms"]["latent"]["mean_s"] / report["reader_arms"]["text"]["mean_s"]
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    (args.out / "paired.jsonl").write_text("".join(json.dumps(r) + "\n" for r in observations))


if __name__ == "__main__":
    main()

