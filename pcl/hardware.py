"""Profile the local 1.7B frozen decoder on diagnostic facts at microbatch one."""
import argparse
import gc
import json
from pathlib import Path
import statistics
import time

import psutil
import torch

from .models import Encoder
from .reader import Projector, Reader, checkpoint_identity, facts


def vram_cap(decoder):
    return {"qwen": 15 * 2**29, "qwen17": 8 * 2**30}[decoder]


def select_microbatch(probes, decoder):
    eligible = [p["batch"] for p in probes if 0 < p.get("peak_reserved", 0) <= vram_cap(decoder)]
    return max(eligible, default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(7)
    rows = facts("p0")
    encoder = Encoder("mpnet")
    values = encoder.encode([r["statement"] for r in rows]).clone().cuda()
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    reader = Reader("cuda", "qwen17")
    projector = Projector(values.shape[1], reader.embeddings.embedding_dim).cuda()
    projector.condition(values, "center-rms")
    opt = torch.optim.AdamW(projector.parameters(), lr=1e-4)
    process = psutil.Process()
    durations, losses = [], []
    rss = process.memory_info().rss
    for i in range(112):
        j = i % len(rows)
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = reader.loss([rows[j]], projector(values[j:j + 1]))
        (loss / 16).backward()
        if (i + 1) % 16 == 0:
            torch.nn.utils.clip_grad_norm_(projector.parameters(), 1)
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
        losses.append(float(loss.detach()))
        rss = max(rss, process.memory_info().rss)
    if not all(torch.isfinite(torch.tensor(losses))):
        raise ValueError("Nonfinite diagnostic loss")
    decode = {}
    for evidence in ("text", "latent"):
        latencies, positions = [], []
        for j, row in enumerate(rows[:16]):
            torch.cuda.synchronize()
            start = time.perf_counter()
            if evidence == "text":
                reader.generate([row], "text")
            else:
                reader.generate([row], "latent", projector, values[j:j + 1])
            torch.cuda.synchronize()
            latencies.append(time.perf_counter() - start)
            pre, tail, _ = reader.parts(row, evidence, False)
            positions.append(len(pre) + len(tail) + (8 if evidence == "latent" else 0))
        decode[evidence] = {"queries": len(latencies), "mean_seconds": statistics.mean(latencies),
                            "mean_input_positions": statistics.mean(positions)}
    report = {"decoder": checkpoint_identity("qwen17"), "encoder": checkpoint_identity("mpnet"),
              "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "dtype": str(reader.dtype), "microbatch": 1, "accumulation": 16,
              "warmup_microbatches": 16, "timed_microbatches": 96, "optimizer_updates": 7,
              "mean_microbatch_s": statistics.mean(durations[16:]),
              "median_microbatch_s": statistics.median(durations[16:]),
              "reader_parameters": sum(p.numel() for p in projector.parameters()),
              "decoder_gradients_absent": all(p.grad is None for p in reader.decoder.parameters()),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "max_sampled_training_process_rss": rss, "generation": decode,
              "scope": "Hardware diagnostic on short calibration examples; no held-out 1.7B QA score."}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    (args.out / "microbatches.jsonl").write_text("".join(
        json.dumps({"microbatch": i + 1, "warmup": i < 16, "seconds": dt, "loss": loss}) + "\n"
        for i, (dt, loss) in enumerate(zip(durations, losses))))


if __name__ == "__main__":
    main()

