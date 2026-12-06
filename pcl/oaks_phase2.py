"""Causal raw-chunk text baseline on the immutable OAKS panel."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .oaks_pilot import (
    ROOT,
    accepted,
    digest,
    facts,
    load_worlds,
    norm,
    rank,
    read,
    retrieve,
)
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


def answer(q, events, phase3_same=False):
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
                {
                    p
                    for p, _ in select(
                        "location" if m[1] == "visited" else "acquisition", obj=m[2]
                    )
                }
            )
        )
    m = re.fullmatch(r"How many times has (\w+) (moved to|picked up) (.+)\?", q)
    if m:
        return str(
            len(select("location" if m[2] == "moved to" else "acquisition", m[1], m[3]))
        )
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
    return a if x > y else b if y > x else ("same" if phase3_same else "Equal")


def run(out, phase3_same=False):
    if phase3_same and Path("results/phase2").resolve() in (
        out.resolve(),
        *out.resolve().parents,
    ):
        raise ValueError("Phase 3 diagnostics require a fresh destination")
    worlds = load_worlds(Path("runs/external/oaks-b.json"))
    manifest = ROOT / "manifest.json"
    if (
        digest(manifest)
        != "27f4427dd450a3b94b8076f37ad0b8898582e280d63d486fc21903d6701420d0"
    ):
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
                correct = accepted(
                    answer(q, [e for e in events if e[0] <= tick], phase3_same), gold
                )
                counts["simple_n"] += 1
                counts["simple_correct"] += correct
                if old and {norm(v) for v in old}.isdisjoint(norm(v) for v in gold):
                    counts["changes_n"] += 1
                    counts["changes_correct"] += correct
        for r in panel:
            if r["stream"] != bid:
                continue
            t, q = r["tick"], r["question"]
            pred = answer(q, [e for e in events if e[0] <= t], phase3_same)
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
    path = out if out.suffix == ".json" else out / "oaks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    counts["lag_zero_n"] = sum(r["lag_zero"] for r in details)
    counts["lag_zero_correct"] = sum(r["lag_zero"] and r["correct"] for r in details)
    path.write_text(
        json.dumps(
            {
                "counts": counts,
                "delta": delta,
                "gate": delta >= 0.15,
                "predictions": details,
            },
            indent=2,
        )
        + "\n"
    )


ARMS = {
    "A1": ("curated", "frozen_reader"),
    "A2": ("raw", "frozen_reader"),
    "A3": ("curated", "symbolic"),
    "A4": ("raw", "symbolic"),
}


def disjoint_panel(worlds, historical):
    used = {(r["qid"], r["tick"]) for r in historical}
    panel = []
    for bid in sorted({r["stream"] for r in historical}):
        groups = {}
        for question, q in worlds[bid]["data"]["qas"].items():
            for tick in map(int, q["chunk_to_answer"]):
                qid = q["question_id"]
                if (qid, tick) not in used:
                    groups.setdefault(q["question_type"], []).append(
                        dict(
                            stream=bid,
                            question=question,
                            tick=tick,
                            qid=qid,
                            family=q["question_type"],
                            cohort="disjoint",
                        )
                    )
        for group in groups.values():
            panel.extend(sorted(group, key=lambda r: rank(r["qid"], r["tick"]))[:4])
    return panel


def run_factorial(out, phase3_same):
    from .belief_store import BeliefStore
    from .entity_linker import EntityLinker, calibrate_links
    from .natural_extractor import FrozenLanguageModel, NaturalExtractor
    from .stream_v3 import partition, support_row, verify_support
    from .temporal_search import NaturalTemporalSearch

    path = out if out.suffix == ".json" else out / "oaks-diag.json"
    if Path("results/phase2").resolve() in path.resolve().parents:
        raise ValueError("Phase 3 diagnostics require a fresh destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    if (
        digest(ROOT / "manifest.json")
        != "27f4427dd450a3b94b8076f37ad0b8898582e280d63d486fc21903d6701420d0"
    ):
        raise ValueError("Frozen OAKS panel changed")
    historical = read(ROOT / "manifest.json")["test"]
    worlds = load_worlds(Path("runs/external/oaks-b.json"))
    disjoint = disjoint_panel(worlds, historical)
    (path.parent / "manifest_v3.json").write_text(
        json.dumps(disjoint, indent=2), encoding="utf-8"
    )
    config = verify_support(path.parent)
    settings = read(path.parent / "support-calibration.json")
    model = FrozenLanguageModel("cuda")
    link_threshold = calibrate_links(
        partition(7, True, 128), model.vector, config.alpha_target
    )
    results = []
    for bid in sorted({r["stream"] for r in historical}):
        w = worlds[bid]
        records = facts(w)
        by_id = {r["id"]: r for r in records}
        curated = extract(
            {
                "data": {
                    "chunks": {k: " ".join(v) for k, v in w["data"]["facts"].items()}
                }
            }
        )
        raw_events = extract(w)
        store = BeliefStore(
            settings["cumulative"],
            tau_overwrite=config.tau_overwrite,
            detect_conflicts=True,
        )
        linker = EntityLinker(model.vector, link_threshold)
        extractor = NaturalExtractor(model, linker, store)
        search = NaturalTemporalSearch(store, linker, model, settings["symmetric"])
        for t, chunk in sorted(w["data"]["chunks"].items(), key=lambda p: int(p[0])):
            extractor.ingest(chunk, int(t))
        for label, panel in (
            ("historical_exploratory", historical),
            ("disjoint", disjoint),
        ):
            for r in (r for r in panel if r["stream"] == bid):
                q, t = r["question"], r["tick"]
                ids = retrieve(q, t, records)
                curated_text = "\n".join(
                    by_id[i]["text"]
                    for i in sorted(ids, key=lambda i: by_id[i]["tick"])
                )
                relations = {
                    c.relation for c in store.claims.values() if c.observed <= t
                }
                try:
                    plan = model.plan(q, relations)
                    row = support_row(
                        search,
                        dict(
                            plan=plan,
                            question=q,
                            valid=t,
                            observed=t,
                            truth=None,
                            stratum="oaks",
                        ),
                        None,
                    )
                    raw_text = row["statement"]
                except (KeyError, TypeError, ValueError):
                    raw_text = ""
                responses = {}
                for arm, text in (("A1", curated_text), ("A2", raw_text)):
                    (gen,) = model.reader.generate(
                        [dict(statement=text, question=q)], "text"
                    )
                    responses[arm] = gen["completion"]
                for arm, events in (("A3", curated), ("A4", raw_events)):
                    responses[arm] = answer(
                        q, [e for e in events if e[0] <= t], phase3_same
                    )
                gold = w["data"]["qas"][q]["chunk_to_answer"][str(t)]
                results.append(
                    dict(
                        panel=label,
                        **r,
                        predictions=responses,
                        correct={
                            arm: accepted(v, gold) for arm, v in responses.items()
                        },
                    )
                )
    path.write_text(
        json.dumps(dict(arms=ARMS, predictions=results), indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phase3-same", action="store_true")
    p.add_argument("--phase3-diag", action="store_true")
    args = p.parse_args()
    if args.phase3_diag:
        from scripts.verify_phase3 import require_stage_zero

        require_stage_zero(args.out)
        run_factorial(args.out, args.phase3_same)
    else:
        run(args.out, args.phase3_same)
