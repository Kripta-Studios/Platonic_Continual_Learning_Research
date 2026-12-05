"""Matched two-view adaptation of the same local BERT checkpoint.

JSONL input fields: subject, view_a, view_b, lossy_b. The lossy rendering omits
a decisive value and is used only by Jbad. Shuffle once per epoch with the same
seed across arms. No accumulation: both views of the entire batch are resident.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer


def sigreg(z, directions=128):
    """Epps-Pulley characteristic-function discrepancy along random unit vectors."""
    z = z.float()
    projection = F.normalize(torch.randn(z.shape[-1], directions, device=z.device), dim=0)
    grid = torch.linspace(0, 3, 17, device=z.device)
    target = torch.exp(-grid.square() / 2)
    phase = (z @ projection).unsqueeze(-1) * grid
    error = (phase.cos().mean(0) - target).square() + phase.sin().mean(0).square()
    return len(z) * torch.trapezoid(error * target, grid, dim=-1).mean()


def objective(a, b, arm):
    if arm == "C1":
        logits = F.normalize(a.float()) @ F.normalize(b.float()).T / 0.1
        labels = torch.arange(len(a), device=a.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    if arm in {"J1", "Jbad"}:
        # Prediction towards the mean of the two complete global representations.
        invariance = (a.float() - b.float()).square().mean() / 4
        return 0.95 * invariance + 0.05 * (sigreg(a) + sigreg(b)) / 2
    raise ValueError(arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=["C0", "C1", "J1", "Jbad"])
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines()]
    if not 2 <= args.batch <= len(rows) or args.steps <= 0:
        parser.error("Use a batch of at least two records and at least one update")
    if len({r["subject"] for r in rows}) != len(rows):
        parser.error("Each bootstrap row must have a distinct subject")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True,
                                      add_pooling_layer=False).to(args.device)
    if model.config.model_type != "bert":
        parser.error("This controlled experiment requires a local BERT checkpoint")
    head = nn.Sequential(nn.Linear(model.config.hidden_size, 256), nn.GELU(),
                         nn.Linear(256, 128)).to(args.device)
    optimizer = torch.optim.AdamW([*model.parameters(), *head.parameters()], lr=2e-5)
    updates = 0 if args.arm == "C0" else args.steps
    order = []
    started = time.perf_counter()
    with (args.output / "loss.jsonl").open("w") as log:
        for step in range(updates):
            if len(order) < args.batch:
                order = list(range(len(rows)))
                rng.shuffle(order)
            batch = [rows[order.pop()] for _ in range(args.batch)]
            second = "lossy_b" if args.arm == "Jbad" else "view_b"
            texts = [r["view_a"] for r in batch] + [r[second] for r in batch]
            tokens = tok(texts, padding=True, truncation=False, return_tensors="pt")
            if tokens.input_ids.shape[1] > 64:
                raise ValueError("View exceeds 64 tokens")
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=args.device.startswith("cuda")):
                hidden = model(**tokens.to(args.device)).last_hidden_state[:, 0]
                a, b = head(hidden).chunk(2)
                loss = objective(a, b, args.arm)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at update {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*model.parameters(), *head.parameters()], 1.0)
            optimizer.step()
            log.write(json.dumps({"step": step + 1, "loss": loss.item(),
                                  "elapsed_s": time.perf_counter() - started}) + "\n")
            if (step + 1) % 10 == 0:
                log.flush()
    model.save_pretrained(args.output)
    tok.save_pretrained(args.output)
    manifest = {"arm": args.arm, "seed": args.seed, "steps": updates, "batch": args.batch,
                "sequences_per_update": 2 * args.batch, "input_checkpoint": args.model.name,
                "input_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
                "output_representation": "final encoder CLS before projection head",
                "torch": str(torch.__version__), "elapsed_s": time.perf_counter() - started,
                "peak_reserved_bytes": torch.cuda.max_memory_reserved() if args.device.startswith("cuda") else 0}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

