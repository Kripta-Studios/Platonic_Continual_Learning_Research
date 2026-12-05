"""Read a fixed synthetic catalog panel from one frozen pooled representation."""
import argparse
from collections import Counter
import gc
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from .frozen_stream import write_rows
from .models import Encoder
from .reader import checkpoint_identity, write_json

SEED = 541033
FORMATS = (
    "The catalog number of unit {} is {}.",
    "Unit {} has catalog number {}.",
    "Inventory entry for {} lists the catalog number as {}.",
    "For item {}, the four-digit catalog field reads {}.",
)


def panel():
    rng = random.Random(SEED)
    held = []
    taken = set()
    def row(subject, value, template, version):
        return dict(subject=subject, value=value, template=template, version=version,
                    statement=FORMATS[template].format(subject, value))
    for template in (0, 2, 3):
        for i in range(64):
            while True:
                num = rng.randrange(1000) if i % 4 == 0 else rng.randrange(1000, 10000)
                a = f"{num:04d}"
                chars = list(a)
                x, y = rng.sample(range(1, 4), 2)
                chars[x], chars[y] = chars[y], chars[x]
                b = "".join(chars)
                if a != b and a not in taken and b not in taken:
                    break
            taken.update((a, b))
            subject = f"unit-{rng.getrandbits(52):013x}"
            held.extend([row(subject, a, template, 0), row(subject, b, template, 1)])
    pool = sorted({f"{n:04d}" for n in range(10000)} - taken)
    training = [row(f"unit-{rng.getrandbits(52):013x}", code, i % 2, 0)
                for i, code in enumerate(rng.sample(pool, 4096))]
    assert len({r["subject"] for r in training + held}) == 4096 + 192
    return training, held


def ridge(x, y, test):
    gram = x.T @ x
    gram.diagonal().add_(0.1 * gram.diagonal().mean())
    target = F.one_hot(y, num_classes=10).reshape(len(x), 40).float()
    return (test @ torch.linalg.solve(gram, x.T @ (target - target.mean(0))) +
            target.mean(0)).reshape(-1, 4, 10)


def logits(features, held, labels, mode):
    n = 256 if mode == "ridge-256" else len(features)
    mean, scale = features[:n].mean(0), features[:n].std(0).clamp_min(1e-5)
    x, test = (features[:n] - mean) / scale, (held - mean) / scale
    if mode.startswith("ridge"):
        return ridge(x, labels[:n], test)
    torch.manual_seed(SEED)
    reader = nn.Sequential(nn.Linear(x.shape[1], 256), nn.GELU(), nn.Linear(256, 40))
    optim = torch.optim.AdamW(reader.parameters(), lr=0.001)
    for _ in range(20):
        for idx in torch.randperm(n).split(128):
            loss = F.cross_entropy(reader(x[idx]).reshape(-1, 10), labels[idx].flatten())
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
    with torch.inference_mode():
        return reader(test).reshape(-1, 4, 10)


def summarize(rows):
    summary = {}
    for template in (0, 2, 3):
        results = [r for r in rows if r["template"] == template]
        pairs = Counter(r["subject"] for r in results if r["correct"])
        summary[str(template)] = dict(n=len(results), exact=sum(r["correct"] for r in results),
                                      subjects=64, both=sum(v == 2 for v in pairs.values()),
                                      wrong_vector_exact=sum(r["wrong_vector"] == r["value"] for r in results))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/native_gate"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    training, held = panel()
    write_rows(args.out / "train.jsonl.gz", training)
    write_rows(args.out / "development.jsonl.gz", held)
    labels = torch.tensor([[int(d) for d in r["value"]] for r in training])
    all_results = []
    report = {}
    for encoder_name in ("mpnet", "jepa"):
        start = time.perf_counter()
        encoder = Encoder(encoder_name, args.device)
        x = encoder.encode([r["statement"] for r in training + held], 64).bfloat16().float()
        del encoder
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
        report[encoder_name] = dict(encoding_and_load_seconds=time.perf_counter() - start)
        for mode in ("ridge-256", "ridge-4096", "mlp-4096"):
            scores = logits(x[:len(training)], x[len(training):], labels, mode)
            preds = ["".join(map(str, digits)) for digits in scores.argmax(-1).tolist()]
            results = []
            for i, r in enumerate(held):
                group_start = i // 128 * 128
                wrong = preds[group_start + (i + 2) % 128]
                results.append(r | dict(encoder=encoder_name, reader=mode, prediction=preds[i],
                                        wrong_vector=wrong, correct=r["value"] == preds[i]))
            report[encoder_name][mode] = summarize(results)
            all_results.extend(results)
        print(encoder_name, report[encoder_name], flush=True)
    write_rows(args.out / "predictions.jsonl.gz", all_results)
    write_json(args.out / "report.json", dict(seed=SEED, device=args.device,
               checkpoints={n:checkpoint_identity(n) for n in ("mpnet","jepa")}, results=report))


if __name__ == "__main__":
    main()
