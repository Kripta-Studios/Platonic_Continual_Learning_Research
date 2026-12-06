"""Alias-rich controlled prose stream with time-indexed truth and extraction noise."""

import argparse
import gzip
import json
import random
import re
from collections import Counter
from pathlib import Path

from .belief_store import BeliefStore, Claim
from .protocol import SEEDS, validate_panel

FIRST = (
    "Amber",
    "Birch",
    "Cedar",
    "Dawn",
    "Elm",
    "Fern",
    "Gold",
    "Hazel",
    "Iris",
    "Jade",
    "Lake",
    "Moss",
    "North",
    "Oak",
    "Pine",
    "Quartz",
)
LAST = (
    "Bay",
    "Creek",
    "Downs",
    "Falls",
    "Grove",
    "Heath",
    "Isle",
    "Knoll",
    "Lane",
    "Marsh",
    "Park",
    "Ridge",
    "Sands",
    "Trail",
    "Vale",
    "Wood",
)
NAMES = [a + " " + b for a in FIRST for b in LAST]
PATTERNS = [
    (re.compile(pattern), relation)
    for pattern, relation in (
        (r"(.+) reports to (.+)\.", "lead"),
        (r"(.+) now works under (.+)\.", "lead"),
        (r"(.+) is based in (.+)\.", "place"),
        (r"(.+) moved operations to (.+)\.", "place"),
        (r"(.+) completed a visit to (.+)\.", "visit"),
        (r"(.+) lost its assigned lead\.", "retract"),
    )
]


def decode(sentence, aliases, tick, observed):
    for pattern, relation in PATTERNS:
        m = pattern.fullmatch(sentence)
        if m:
            subject = aliases.get(m[1], m[1])
            value = None if relation == "retract" else aliases.get(m[2], m[2])
            return Claim(
                str(tick),
                subject,
                "lead" if relation == "retract" else relation,
                value,
                tick,
                observed,
                sentence,
            )
    raise ValueError(f"Unknown stream construction: {sentence}")


def world(index):
    name = NAMES[index]
    alias = name.split()[0] + " office"
    old, new = (NAMES[(index + d) % 256] + " team" for d in (3, 17))
    a, b, c = (NAMES[(index + d) % 256] for d in (32, 68, 124))
    sentences = [
        f"{name} reports to {old}.",
        f"{old} is based in {a}.",
        f"{new} is based in {b}.",
        f"{alias} now works under {new}.",
        f"{new} moved operations to {c}.",
        f"{alias} completed a visit to {b}.",
        f"{name} completed a visit to {c}.",
        f"{name} lost its assigned lead.",
    ]
    # Tick four is received one transaction late.
    cases = [
        ("replace", "lookup", alias, "lead", 5, 5, None, new),
        ("two_hop", "follow", alias, "lead", 5, 5, "place", c),
        ("delayed", "follow", alias, "lead", 4, 4, "place", a),
        ("historical", "follow", alias, "lead", 4, 8, "place", b),
        ("count", "count", alias, "visit", 7, 8, None, 2),
        ("compare", "compare", alias, "visit", 7, 8, old, name),
        ("retracted", "lookup", alias, "lead", 8, 8, None, None),
        ("unknown", "lookup", old, "lead", 8, 8, None, None),
    ]
    return {alias: name}, sentences, cases


def long_passages(tokenizer, seed, length):
    """Interleave a causal two-hop update with independent, whole distractor sentences."""
    rng = random.Random(seed)
    worlds = [world(i) for i in range(256)]
    sizes = {
        s: len(tokenizer.encode(s, add_special_tokens=False))
        for _, sentences, _ in worlds
        for s in sentences
    }
    for i, (aliases, sentences, cases) in enumerate(worlds):
        alias, name = next(iter(aliases.items()))
        intro = f"The {alias} is also known as {name}."
        support = sentences[:5]
        # Exclude every distractor sharing either of the two referenced teams.
        teams = {
            support[0].removeprefix(name + " reports to ").rstrip("."),
            support[3].removeprefix(alias + " now works under ").rstrip("."),
        }
        pool = [
            s
            for j, (_, other, _) in enumerate(worlds)
            if i != j
            for s in (other[0], other[1], other[2], other[4], other[6])
            if not any(t in s for t in teams)
        ]
        rng.shuffle(pool)
        size = len(tokenizer(intro).input_ids) + sum(sizes[s] for s in support)
        group = []
        for s in pool:
            if size + sizes[s] > length:
                break
            group.append(s)
            size += sizes[s]
        positions = sorted(rng.sample(range(len(group) + len(support)), len(support)))
        for pos, s in zip(positions, support):
            group.insert(pos, s)
        yield {
            "id": i,
            "text": " ".join([intro, *group]),
            "tokens": size,
            "evidence": [n + 1 for n in positions],
            "question": ask_text(cases[1]),
            "answer": cases[1][-1],
            "sentences": [intro, *group],
        }


def ask_text(case):
    _, op, sub, _, _, _, arg, _ = case
    return {
        "lookup": f"Who leads {sub}?",
        "follow": f"Where is the team leading {sub} based?",
        "count": f"How many visits has {sub} completed?",
        "compare": f"Who completed more visits, {sub} or {arg}?",
    }[op]


def run(out, device="cuda", noise_kind="omission"):
    from dataclasses import replace

    from .models import Encoder
    from .temporal_search import TemporalSearch

    texts = set()
    for i in range(256):
        _, sentences, cases = world(i)
        texts.update(sentences)
        texts.update(ask_text(case) for case in cases)
    texts = sorted(texts)
    encoder = Encoder("mpnet", device=device)
    vectors = dict(zip(texts, encoder.encode(texts).numpy(), strict=True))
    del encoder
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    experiment = "stream" if noise_kind == "omission" else "stream-misbinding"
    with gzip.open(out / f"{experiment}-paired.jsonl.gz", "wt", encoding="utf-8") as log:
        for noise in (0, 0.1, 0.25):
            counts, panel = {}, []
            for seed in SEEDS:
                rng = random.Random(seed)
                for i in range(256):
                    aliases, sentences, cases = world(i)
                    store = BeliefStore(cumulative=["visit"])
                    for j, s in enumerate(sentences, 1):
                        claim = decode(s, aliases, j, max(5, j) if j == 4 else j)
                        if rng.random() < noise:
                            if noise_kind == "omission":
                                continue
                            # Attach the extracted event to the wrong entity in the same
                            # world. Retractions can now invalidate an unrelated subject.
                            old_team = NAMES[(i + 3) % 256] + " team"
                            claim = replace(
                                claim, subject=old_team if claim.subject != old_team else NAMES[i]
                            )
                        store.add(claim)
                    search = TemporalSearch(store, aliases, vectors.__getitem__)
                    for case in cases:
                        group, _, _, _, v, t, _, gold = case
                        pred = search.ask(ask_text(case), v, t)
                        row = {
                            "seed": seed,
                            "item": i,
                            "stratum": group,
                            "noise": noise,
                            "prediction": pred,
                            "truth": gold,
                        }
                        log.write(json.dumps(row) + "\n")
                        panel.append(row)
                        counts.setdefault(group, Counter()).update(n=1, correct=pred == gold)
            validate_panel(panel)
            summary[str(noise)] = counts
    (out / f"{experiment}.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phase3", action="store_true")
    p.add_argument("--k-witness", type=int, default=1)
    p.add_argument("--calibrate-n", type=int, default=128)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--longstream-only", action="store_true")
    p.add_argument("--noise-kind", choices=("omission", "misbinding"), default="omission")
    args = p.parse_args()
    if args.phase3:
        from .stream_v3 import run as run_phase3
        from .natural_extractor import run_from_stream
        run_phase3(args.out, args.calibrate_n, 256, args.seeds, args.k_witness, args.device)
        run_from_stream(args.out / "natural_worlds.jsonl.gz", args.out, args.device)
        raise SystemExit(0)
    if not args.longstream_only:
        run(args.out, args.device, args.noise_kind)
    if args.noise_kind == "misbinding" and not args.longstream_only:
        raise SystemExit(0)
    from transformers import AutoTokenizer

    from .models import checkpoint

    tokenizer = AutoTokenizer.from_pretrained(checkpoint("mpnet"), local_files_only=True)
    with gzip.open(args.out / "longstream.jsonl.gz", "wt", encoding="utf-8") as f:
        for length in (640, 1024, 2048):
            for row in long_passages(tokenizer, 7, length):
                assert 512 <= len(tokenizer(row["text"]).input_ids) == row["tokens"] <= length
                f.write(json.dumps(row) + "\n")
