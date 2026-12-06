"""Causal raw-chunk text baseline on the immutable OAKS panel."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .oaks_pilot import ROOT, accepted, digest, facts, load_worlds, norm, read
from .oaks_simple_state import EVENTS, question_key


def extract(world):
    events = []
    for tick, chunk in sorted(world["data"]["chunks"].items(), key=lambda p: int(p[0])):
        for sentence in re.findall(r"[^.!?]+[.!?]", " ".join(chunk.split())):
            for kind, pattern in EVENTS.items():
                match = pattern.search(sentence)
                if match:
                    person, obj = match.groups()
                    events.append((int(tick), kind, person, obj))
    return events


def answer(q, events):
    try:
        kind, entity = question_key(q)
    except ValueError:
        pass
    else:
        for _, k, person, obj in reversed(events):
            if k == kind and (person if k == "location" else obj) == entity:
                return obj if k == "location" else person
        return "Unknown"

    def select(kind, person=None, obj=None):
        return [
            (p, o)
            for _, k, p, o in events
            if k == kind and person in (None, p) and obj in (None, o)
        ]

    m = re.fullmatch(r"How many unique people have (visited|held) (.+)\?", q)
    if m:
        return str(
            len(
                {p for p, _ in select("location" if m[1] == "visited" else "acquisition", obj=m[2])}
            )
        )
    m = re.fullmatch(r"How many times has (\w+) (moved to|picked up) (.+)\?", q)
    if m:
        return str(len(select("location" if m[2] == "moved to" else "acquisition", m[1], m[3])))
    m = re.fullmatch(r"Where was (\w+) the last time (\w+) moved to the (.+)\?", q)
    if m:
        current = result = "Unknown"
        for _, kind, p, o in events:
            if kind == "location":
                if p == m[1]:
                    current = o
                if p == m[2] and o == m[3]:
                    result = current
        return result
    m = re.fullmatch(r"Who most recently traveled directly from (.+) to (.+)\?", q)
    if m:
        current, result = {}, "Unknown"
        for _, kind, p, o in events:
            if kind == "location":
                if current.get(p) == m[1] and o == m[2]:
                    result = p
                current[p] = o
        return result
    m = re.fullmatch(r"Which location did (\w+) visit more often, (.+) or (.+)\?", q)
    if m:
        a, b = m[2], m[3]
        x, y = len(select("location", m[1], a)), len(select("location", m[1], b))
    else:
        m = re.fullmatch(r"Who dropped more objects, (\w+) or (\w+)\?", q)
        if not m:
            return "Unknown"
        a, b = m.groups()
        x, y = len(select("drop", a)), len(select("drop", b))
    return a if x > y else b if y > x else "Equal"


def run(out):
    worlds = load_worlds(Path("runs/external/oaks-b.json"))
    manifest = ROOT / "manifest.json"
    if digest(manifest) != "27f4427dd450a3b94b8076f37ad0b8898582e280d63d486fc21903d6701420d0":
        raise ValueError("Frozen OAKS manifest changed")
    panel = read(manifest)["test"]
    baseline = {
        (r["qid"], r["tick"]): r["correct"]
        for r in map(json.loads, (ROOT / "test-scored.jsonl").read_text().splitlines())
        if r["arm"] == "text"
    }
    details, counts = [], Counter()
    for bid in sorted({r["stream"] for r in panel}):
        world = worlds[bid]
        events = extract(world)
        counts["curated"] += len(facts(world))
        counts["raw_regex_occurrences"] += sum(
            1
            for chunk in world["data"]["chunks"].values()
            for pattern in EVENTS.values()
            for _ in pattern.finditer(chunk)
        )
        counts["normalized_sentence_matches"] += len(events)
        for q, item in world["data"]["qas"].items():
            if item["question_type"] != "simple_facts":
                continue
            labels = item["chunk_to_answer"]
            for t, gold in labels.items():
                tick = int(t)
                old = labels.get(str(tick - 1), [])
                correct = accepted(answer(q, [e for e in events if e[0] <= tick]), gold)
                counts["simple_n"] += 1
                counts["simple_correct"] += correct
                if old and {norm(v) for v in old}.isdisjoint(norm(v) for v in gold):
                    counts["changes_n"] += 1
                    counts["changes_correct"] += correct
        for r in panel:
            if r["stream"] != bid:
                continue
            t, q = r["tick"], r["question"]
            pred = answer(q, [e for e in events if e[0] <= t])
            gold = world["data"]["qas"][q]["chunk_to_answer"][str(t)]
            current = accepted(pred, gold)
            # Blind diagnostic: a direct witness for the asked key arrived in the
            # label-change chunk. The witness value is never compared to gold to select rows.
            lag_zero = False
            if r["family"] == "simple_facts" and r["cohort"] == "changed":
                kind, entity = question_key(q)
                lag_zero = any(
                    tick == t and k == kind and (p if k == "location" else o) == entity
                    for tick, k, p, o in events
                )
            details.append(
                {
                    "qid": r["qid"],
                    "tick": t,
                    "cohort": r["cohort"],
                    "family": r["family"],
                    "lag_zero": lag_zero,
                    "prediction": pred,
                    "gold": gold,
                    "correct": current,
                    "flat": baseline[r["qid"], t],
                }
            )
    assert len(details) == 128
    delta = sum(int(r["correct"]) - int(r["flat"]) for r in details) / 128
    out.mkdir(parents=True, exist_ok=True)
    counts["lag_zero_n"] = sum(r["lag_zero"] for r in details)
    counts["lag_zero_correct"] = sum(r["lag_zero"] and r["correct"] for r in details)
    (out / "oaks.json").write_text(
        json.dumps(
            {"counts": counts, "delta": delta, "gate": delta >= 0.15, "predictions": details},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
