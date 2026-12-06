"""Causal support calibration and frozen-decoder PMI on temporal text candidates."""

import argparse
import gzip
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .belief_store import AdaptiveSupport, BeliefStore
from .protocol import SEEDS
from .reader import Reader, write_json
from .stream_v2 import decode, world


@torch.inference_mode()
def scores(reader, rows, evidence):
    results = []
    for i in range(0, len(rows), 16):
        x, mask, labels = reader.batch(rows[i : i + 16], evidence, training=True)
        position = (mask.cumsum(1) - 1).clamp_min(0)
        hidden = reader.decoder.model(
            inputs_embeds=x, attention_mask=mask, position_ids=position, use_cache=False
        ).last_hidden_state
        for states, target in zip(hidden, labels):
            valid = target[1:] != -100
            logits = reader.decoder.lm_head(states[:-1][valid]).float()
            results.append(float(logits.log_softmax(-1).gather(1, target[1:][valid, None]).sum()))
    return results


def examples(seed, noise, calibration=False):
    rng = random.Random(seed)
    for i in range(64 if calibration else 256):
        aliases, sentences, cases = world(i)
        if calibration:
            # Disjoint identities, same temporal grammar as the held-out worlds.
            aliases = {"Cal " + k: "Cal " + v for k, v in aliases.items()}
            sentences = ["Cal " + s for s in sentences]
        store = BeliefStore()
        for t, s in enumerate(sentences, 1):
            if rng.random() >= noise:
                store.add(decode(s, aliases, t, 5 if t == 4 else t))
        for case in (cases[0], cases[-2], cases[-1]):
            _, _, sub, rel, v, t, _, gold = case
            if calibration:
                sub = "Cal " + sub
            versions = list(store.versions(aliases.get(sub, sub), rel, v, t))
            active = [c for c, status, _ in versions if status == "ACTIVE"]
            claim = active[0] if active else None
            # Separate exact-match entity support from competing eligible identities.
            size = max(2, sum(c.observed <= t and c.valid <= v for c in store.claims.values()))
            margin = AdaptiveSupport.margin(claim.confidence if claim else 0, 0, size)
            yield {
                "question": f"Who leads {sub}?",
                "answer": claim.value if claim else "Unknown",
                "statement": claim.text if claim else "",
                "available": bool(claim),
                "truth": gold,
                "margin": margin,
                "world": i,
                "condition": case[0],
            }


def run(out):
    reader = Reader("cuda")
    cache, report = {}, {}
    with gzip.open(out / "support-paired.jsonl.gz", "wt", encoding="utf-8") as log:
        for noise in (0, 0.1, 0.25):
            for seed in SEEDS:
                calibration = [
                    r["margin"]
                    for r in examples(seed + 1000, noise, True)
                    if r["available"] and r["truth"] == r["answer"]
                ]
                gate = AdaptiveSupport(calibration)
                rows = list(examples(seed, noise))
                missing = {
                    (r["question"], r["answer"], r["statement"]): r for r in rows if r["available"]
                }
                pending = [row for key, row in missing.items() if key not in cache]
                for r, yes, no in zip(
                    pending, scores(reader, pending, "text"), scores(reader, pending, "empty")
                ):
                    cache[r["question"], r["answer"], r["statement"]] = (yes, no)
                counts = Counter()
                for r in rows:
                    yes, no = cache.get((r["question"], r["answer"], r["statement"]), (0.0, 0.0))
                    accepted = bool(r["available"] and gate.accepts(r["margin"], yes, no))
                    pred = r["answer"] if accepted else None
                    counts.update(
                        n=1,
                        correct=pred == r["truth"],
                        unknown=r["truth"] is None,
                        false_accept=r["truth"] is None and accepted,
                    )
                    log.write(
                        json.dumps(dict(**r, seed=seed, noise=noise, prediction=pred, pmi=yes - no))
                        + "\n"
                    )
                    if r["available"] and r["truth"] == r["answer"]:
                        gate.observe(
                            r["margin"], r["margin"] < np.quantile(gate.margins, gate.alpha)
                        )
                report[f"{noise}/{seed}"] = counts
    write_json(out / "support.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
