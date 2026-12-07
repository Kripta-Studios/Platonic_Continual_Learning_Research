"""Single-witness bitemporal text control with disjoint calibration worlds."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import gzip
from itertools import islice
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

import numpy as np

from .belief_store import AdaptiveSupport, BeliefStore, Claim
from .entity_linker import EntityLinker, calibrate_links
from .protocol import SEEDS, validate_panel
from .reader import write_json
from .stream_v2 import NAMES
from .support_gate import FrozenSupport, calibrate, contextual_pmi
from .temporal_search import NaturalTemporalSearch
from . import temporal_checkpoints as checkpoints


def world(index, calibration=False):
    prefix = "Cal " if calibration else ""

    def name(offset):
        return prefix + NAMES[(index + offset) % len(NAMES)]

    unit, old, new, first, second, last, peer = [
        name(d) for d in (0, 3, 17, 32, 68, 124, 201)
    ]
    claims, queries = [], []

    def turn(t, v, s, r, value, text):
        claims.append(asdict(Claim(str(t), s, r, value, v, t, text)))

    def case(group, question, op, s, r, truth, t, v=None, argument=None):
        queries.append(
            dict(
                stratum=group,
                question=question,
                truth=truth,
                observed=t,
                valid=t if v is None else v,
                plan=dict(operator=op, subject=s, relation=r, argument=argument),
            )
        )

    stable = name(222)
    turn(1, 1, stable, "registered_at", first, f"{stable} is registered in {first}.")
    turn(2, 2, unit, "reports_to", old, f"{unit} reports to {old}.")
    turn(3, 3, old, "base", first, f"{old} is based in {first}.")
    reference = f" The next update concerns {unit}."
    turn(4, 4, new, "base", second, f"{new} operates out of {second}." + reference)
    turn(
        5,
        4,
        unit,
        "reports_to",
        new,
        f"The unit now reports to {new}, effective at time 4.",
    )
    turn(
        6, 6, new, "base", last, f"{new} moved its headquarters to {last}." + reference
    )
    turn(7, 7, unit, "visit", second, f"They completed a visit to {second}.")
    turn(8, 8, unit, "visit", last, f"They also visited {last}.")
    turn(9, 9, unit, "reports_to", None, f"{unit} no longer reports to anyone.")
    turn(
        10,
        10,
        unit,
        "collaborates",
        peer,
        f"{unit} and {peer} collaborate with each other.",
    )
    alternate = f"the {name(230)} office"
    turn(11, 11, alternate, "alias", unit, f"{unit} is also known as {alternate}.")
    case(
        "alias",
        f"Who collaborates with {alternate}?",
        "lookup",
        alternate,
        "collaborates",
        peer,
        11,
    )
    for t in range(12, 51):
        person = name(t + 75)
        turn(t, t, person, "filed", f"report {t}", f"{person} filed report {t}.")
    case("replace", f"Who supervises {unit}?", "lookup", unit, "reports_to", new, 6)
    ask = f"Where is the supervisor of {unit} based?"
    case("two_hop", ask, "multi_hop", unit, "reports_to", last, 6, argument="base")
    case("delayed", ask, "multi_hop", unit, "reports_to", first, 4, argument="base")
    case(
        "historical",
        ask,
        "multi_hop",
        unit,
        "reports_to",
        second,
        8,
        v=4,
        argument="base",
    )
    case("count", f"How many visits has {unit} made?", "count", unit, "visit", 2, 8)
    case(
        "compare",
        f"Who made more visits, {unit} or {old}?",
        "compare",
        unit,
        "visit",
        unit,
        8,
        argument=old,
    )
    case("retracted", f"Who supervises {unit}?", "lookup", unit, "reports_to", None, 9)
    case("unknown", f"Who supervises {old}?", "lookup", old, "reports_to", None, 9)
    case(
        "symmetric",
        f"Who cooperates with {peer}?",
        "lookup",
        peer,
        "collaborates",
        unit,
        10,
    )
    for t in (20, 50):
        case(
            f"stable{t}",
            f"Where is {stable} registered?",
            "lookup",
            stable,
            "registered_at",
            first,
            t,
        )
    return dict(
        item=index,
        world=prefix + str(index),
        split="cal" if calibration else "test",
        turns=claims,
        queries=queries,
    )


def partition(seed, calibration, n):
    if n != (128 if calibration else 256):
        raise ValueError("Expected 128 Cal worlds or 256 held-out worlds")
    order = list(range(n))
    panel_seed = seed + 1000 if calibration else seed
    random.Random(panel_seed).shuffle(order)
    for i in order:
        yield dict(world(i, calibration), seed=panel_seed)


def relation_schema(worlds):
    cumulative, symmetric = set(), set()
    for w in worlds:
        if w["split"] != "cal":
            raise ValueError(
                "Relation schema may only be estimated on calibration data"
            )
        for q in w["queries"]:
            plan = q["plan"]
            if (
                plan["operator"] == "count"
                and isinstance(q["truth"], int)
                and q["truth"] > 1
            ):
                cumulative.add(plan["relation"])
            if any(
                c["relation"] == plan["relation"]
                and c["subject"] == q["truth"]
                and c["value"] == plan["subject"]
                for c in w["turns"]
            ):
                symmetric.add(plan["relation"])
    return cumulative, symmetric


def witness_losses(rng, probability, k=1, rho=0):
    if (
        not 0 <= probability <= 1
        or k not in (1, 2)
        or rho not in (0, 0.5)
        or (k == 1 and rho)
    ):
        raise ValueError("Invalid witness noise design")
    first = rng.random() < probability
    if k == 1:
        return (first,)
    return first, first if rng.random() < rho else rng.random() < probability


def second_witness(c):
    phrases = {
        "registered_at": f"Records list {c.value} as the registration location for {c.subject}.",
        "reports_to": (
            f"Supervision of {c.subject} is assigned to {c.value}."
            if c.value
            else f"There is no supervisor for {c.subject}."
        ),
        "base": f"The headquarters of {c.subject} are in {c.value}.",
        "visit": f"A visit to {c.value} by {c.subject} has been logged.",
        "collaborates": f"{c.value} works in partnership with {c.subject}.",
        "alias": f"Another name for {c.value} is {c.subject}.",
        "filed": f"The filing of {c.value} is attributed to {c.subject}.",
    }
    return phrases[c.relation]


def _perturb(claim, rng, probability, kind, wrong_entity, k, rho):
    if kind not in {"omission", "misbinding"}:
        raise ValueError("Unknown noise kind")
    losses = witness_losses(rng, probability, k, rho)
    if kind == "omission" and all(losses):
        return None
    if kind == "misbinding" and all(losses):
        claim = replace(claim, subject=wrong_entity)
    if kind == "omission" and k == 2:
        # Both witnesses describe one event: keep the surviving text without
        # double-counting the underlying event in count/compare queries.
        statement = second_witness(claim)
        if losses[0]:
            claim = replace(claim, text=statement)
        elif not losses[1]:
            claim = replace(claim, text=claim.text + "\n" + statement)
    return claim


def _ground_pair(claim, context):
    statement = json.dumps(
        [
            claim.subject,
            claim.relation,
            claim.value,
            "assert" if claim.value is not None else "retract",
        ],
        ensure_ascii=False,
    )
    return statement, context + "\n" + claim.text


def inject(
    store,
    claim,
    rng,
    probability,
    kind,
    wrong_entity,
    *,
    model=None,
    context="",
    linker=None,
    k=1,
    rho=0,
    sensor=False,
):
    noisy = _perturb(claim, rng, probability, kind, wrong_entity, k, rho)
    _ingest(store, claim, noisy, model, context, linker, sensor)


def _ingest(store, original, claim, model, context, linker, sensor):
    if claim is None:
        if not sensor:
            entities = (
                [original.subject]
                if linker is None
                else linker.mentions(original.text, original.observed)
            )
            if linker is not None and not entities:
                entities = linker.mentions(context, original.observed)
            store.mark_gap(original.observed, original.valid, entities, original.text)
        return
    if model is not None:
        claim = replace(claim, grounding=model.ground(*_ground_pair(claim, context)))
    store.add(claim)
    if linker is not None and claim.value is not None:
        active = store.values(
            claim.subject, claim.relation, claim.valid, claim.observed
        )
        if claim.value in active:
            if claim.relation == "alias":
                linker.alias(claim.subject, claim.value, claim.observed)
            else:
                linker.remember(claim.subject, claim.text, claim.observed)
            linker.remember(claim.value, claim.text, claim.observed)


def support_row(search, q, baseline):
    plan, question, valid, observed = (
        q["plan"],
        q["question"],
        q["valid"],
        q["observed"],
    )
    prediction = search.execute(plan, question, valid, observed)
    if plan.get("valid") is not None:
        if type(plan["valid"]) is not int or plan["valid"] > valid:
            raise ValueError("Invalid as-of time")
        valid = plan["valid"]
    subject = search.linker.resolve(plan["subject"], question, observed)
    relevant = {(subject, plan["relation"])}
    if plan["operator"] == "compare":
        relevant.add((plan["argument"], plan["relation"]))
    candidate_scores = {}
    if plan["operator"] == "multi_hop":
        first = search.rank(
            question, plan["subject"], plan["relation"], valid, observed
        )
        candidate_scores = dict(
            search.paths(first, question, plan["argument"], valid, observed)
        )
        for _, name, _ in first[:3]:
            relevant.add((name, plan["argument"]))
    elif plan["operator"] in {"lookup", "abstain_check", "temporal_as_of"}:
        for _, value, score in search.rank(
            question, subject, plan["relation"], valid, observed
        ):
            probability = float(np.exp(-np.logaddexp(0, -score)))
            candidate_scores[value] = max(probability, candidate_scores.get(value, 0.0))
    if plan["relation"] in search.symmetric:
        relevant.update(
            (c.subject, c.relation)
            for c in search.store.claims.values()
            if c.value == subject and c.relation == plan["relation"]
        )
    versions = sorted(
        (
            r
            for s, rel in relevant
            for r in search.store.versions(s, rel, valid, observed)
        ),
        key=lambda r: (r[0].observed, r[0].id),
    )
    gaps = [
        g
        for g in search.store.gaps
        if g.valid <= valid
        and g.observed <= observed
        and any(s in g.entities for s, _ in relevant)
    ]
    context = [(c.observed, f"[{status}] {c.text}") for c, status, _ in versions]
    context += [(g.observed, f"[unparsed_turn_gap] {g.text}") for g in gaps]
    strength = min(
        (score for _, state, score in versions if state == "ACTIVE"), default=0.0
    )
    risks = [
        float(np.exp(-np.logaddexp(0, -s)))
        for _, state, s in versions
        if state in {"CONFLICT", "RETRACTED", "NEEDS_RECHECK"}
    ]
    risk = max([0.5 if gaps else 0.0, *risks])
    return dict(
        condition="stable" if q["stratum"].startswith("stable") else q["stratum"],
        stratum=q["stratum"],
        answer=prediction,
        truth=q["truth"],
        available=prediction is not None,
        question=question,
        statement="\n".join(s for _, s in sorted(context)[-8:]),
        ground_logodds=strength,
        baseline=baseline,
        margin=AdaptiveSupport.margin(
            candidate_scores.get(
                prediction, float(np.exp(-np.logaddexp(0, -strength)))
            ),
            max(
                (
                    score
                    for value, score in candidate_scores.items()
                    if value != prediction
                ),
                default=0.0,
            ),
            len(versions),
            retract_risk=risk,
        ),
    )


def _observations(w, probability, kind, k, rho):
    rng = random.Random(f"{w['seed']}:{w['item']}:{kind}")
    history = []
    for record in w["turns"]:
        claim = Claim(**record)
        wrong = w["turns"][1]["value"]
        if wrong == claim.subject:
            wrong = w["turns"][0]["subject"]
        yield (
            claim,
            _perturb(claim, rng, probability, kind, wrong, k, rho),
            "\n".join(history[-2:]),
        )
        history.append(claim.text)


def _world_rows(w, model, schema, probability, kind, threshold, k, rho, observations):
    store = BeliefStore(schema[0], tau_overwrite=threshold, detect_conflicts=True)
    baseline = BeliefStore(schema[0])
    linker = EntityLinker(model.vector, model.link_threshold)
    for original, claim, context in observations:
        _ingest(baseline, original, claim, None, context, None, True)
        _ingest(store, original, claim, model, context, linker, False)
    search = NaturalTemporalSearch(store, linker, model, schema[1])
    rows = []
    for q in w["queries"]:
        plan = q["plan"]
        op = {
            "multi_hop": "follow",
            "lookup": "lookup",
            "count": "count",
            "compare": "compare",
        }[plan["operator"]]
        old = baseline.answer(
            op,
            plan["subject"],
            plan["relation"],
            q["valid"],
            q["observed"],
            plan.get("argument"),
        )
        row = support_row(search, q, old)
        rows.append(
            dict(
                row,
                k=k,
                rho=rho,
                noise=probability,
                noise_kind=kind,
                **{key: w[key] for key in ("seed", "world", "item", "split")},
            )
        )
    return rows


def _fill_pmi(reader, rows, cache):
    pending = {}
    for r in rows:
        if r["available"]:
            key = (r["question"], r["statement"], str(r["answer"]))
            if key not in cache:
                pending[key] = dict(r, answer=key[2])
    if pending:
        values = contextual_pmi(reader, list(pending.values()), batch_size=32)
        cache.update(zip(pending, values, strict=True))
    for row in rows:
        row["pmi"] = (
            cache[row["question"], row["statement"], str(row["answer"])]
            if row["available"]
            else 0.0
        )


def evaluate_world(w, model, schema, probability, kind, threshold, k=1, rho=0):
    observations = _observations(w, probability, kind, k, rho)
    rows = _world_rows(
        w, model, schema, probability, kind, threshold, k, rho, observations
    )
    _fill_pmi(model.reader, rows, {})
    return rows


def _panel_rows(specs, model, schema, threshold, cache=None):
    specs = iter(specs)
    if cache is None:
        cache = {}
    while chunk := list(islice(specs, 32)):
        observations = [list(_observations(*spec)) for spec in chunk]
        model.precache_ground(
            (
                _ground_pair(claim, context)
                for group in observations
                for _, claim, context in group
                if claim is not None
            ),
            batch_size=32,
        )
        rows = []
        for (w, probability, kind, k, rho), group in zip(
            chunk, observations, strict=True
        ):
            rows.extend(
                _world_rows(
                    w, model, schema, probability, kind, threshold, k, rho, group
                )
            )
        _fill_pmi(model.reader, rows, cache)
        yield from rows


def primary_summary(rows):
    if any(r["k"] != 1 for r in rows):
        raise ValueError("Only k=1 observations enter the primary gate")
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["noise_kind"], r["noise"]].append(r)
    if not grouped:
        raise ValueError("Empty primary panel")
    counts = {}
    for (kind, noise), panel in grouped.items():
        validate_panel(panel)
        for r in panel:
            key = f"{kind}/{float(noise)}/{r['stratum']}"
            c = counts.setdefault(key, Counter())
            c.update(
                n=1,
                correct=r["prediction"] == r["truth"],
                answered=r["prediction"] is not None,
                correct_answered=r["prediction"] is not None
                and r["prediction"] == r["truth"],
                false_accept=r["prediction"] is not None and r["truth"] is None,
            )
    return counts


def _read_log(path):
    with gzip.open(path, "rt", encoding="utf-8") as log:
        yield from (json.loads(line) for line in log)


def _calibration_state(config, gate, schema):
    return dict(
        margins=list(gate.margins),
        alpha=gate.alpha,
        negative_margins=list(gate.negative_margins),
        cumulative=sorted(schema[0]),
        symmetric=sorted(schema[1]),
        support_sha256=config.digest(),
    )


def _replay_calibration(out):
    records = list(_read_log(out / "support-calibration-paired.jsonl.gz"))
    worlds = list(partition(SEEDS[0], True, 128))
    gold = {
        (w["world"], q["stratum"]): q["truth"] for w in worlds for q in w["queries"]
    }
    keys = [(r["world"], r["stratum"]) for r in records]
    if (
        len(set(keys)) != len(keys)
        or set(keys) != set(gold)
        or any(r["truth"] != gold[key] for key, r in zip(keys, records))
    ):
        raise ValueError("Invalid Cal-world panel")
    config, gate = calibrate(records, SEEDS[0])
    expected = _calibration_state(config, gate, relation_schema(worlds))
    if expected != json.loads((out / "support-calibration.json").read_bytes()):
        raise ValueError("Support calibration changed")
    return FrozenSupport.load(out / "support-frozen.json", config.digest()), gate


def verify_support(out):
    config, _ = _replay_calibration(out)
    if (
        config.digest()
        != json.loads((out / "temp-v3.json").read_bytes())["support_sha256"]
    ):
        raise ValueError("Temporal support hash mismatch")
    return config


def _check_rows(rows, extract):
    cells = (
        {("omission", 0.0), ("omission", 0.1)}
        if extract
        else {
            (kind, level)
            for kind in ("omission", "misbinding")
            for level in (0.0, 0.1, 0.25)
        }
    )
    worlds = {i: world(i) for i in range(256)}
    gold = {
        (i, q["stratum"]): q["truth"] for i, w in worlds.items() for q in w["queries"]
    }
    seen = set()
    for r in rows:
        key = (r["noise_kind"], r["noise"], r["seed"], r["item"], r["stratum"])
        if (
            key in seen
            or key[:2] not in cells
            or key[2] not in SEEDS
            or key[3:] not in gold
            or r["truth"] != gold[key[3:]]
            or r["k"] != 1
        ):
            raise ValueError(f"Invalid primary paired row {key}")
        seen.add(key)
    if len(seen) != len(cells) * len(SEEDS) * len(gold):
        raise ValueError("Incomplete primary paired panel")


def _event_metrics(path):
    worlds = {i: {c["observed"]: c for c in world(i)["turns"]} for i in range(256)}
    seen, counts = set(), Counter()
    for e in _read_log(path):
        key = e["seed"], e["item"], e["observed"]
        if (
            key in seen
            or key[0] not in SEEDS
            or key[1] not in worlds
            or key[2] not in worlds[key[1]]
        ):
            raise ValueError("Duplicate or unknown extracted turn")
        seen.add(key)
        c = worlds[key[1]][key[2]]
        gold = c["subject"], c["relation"], c["value"]
        extracted = {tuple(triple) for triple in e["extracted"]}
        if type(e["failed"]) is not bool or any(
            len(triple) != 3 for triple in extracted
        ):
            raise ValueError("Invalid extraction log")
        counts.update(
            gold=1,
            extracted=len(extracted),
            matched=int(gold in extracted),
            failed=e["failed"],
            turns=1,
        )
        if c["relation"] == "alias":
            counts.update(alias_n=1, alias_correct=e["link"] == c["value"])
    if len(seen) != len(SEEDS) * sum(map(len, worlds.values())):
        raise ValueError("Incomplete extraction event log")
    return dict(
        counts=counts,
        triplet_f1=2 * counts["matched"] / (counts["extracted"] + counts["gold"]),
        linker_accuracy=counts["alias_correct"] / counts["alias_n"],
        extract_fail_rate=counts["failed"] / counts["turns"],
    )


def _contrast(rows, kind, strata):
    units = defaultdict(list)
    for r in rows:
        if r["noise_kind"] == kind and r["noise"] == 0.1 and r["stratum"] in strata:
            units[r["item"]].append(
                int(r["prediction"] == r["truth"]) - int(r["baseline"] == r["truth"])
            )
    if len(units) != 256 or any(
        len(v) != len(SEEDS) * len(strata) for v in units.values()
    ):
        raise ValueError("Unpaired contrast")
    effects = np.array([np.mean(units[item]) for item in sorted(units)])
    rng = np.random.default_rng(7)
    draws = rng.choice(effects, size=(10000, len(effects))).mean(axis=1)
    estimate = effects.mean()
    p = (1 + np.count_nonzero(np.abs(draws - estimate) >= abs(estimate))) / (
        len(draws) + 1
    )
    return dict(
        difference=float(estimate),
        ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
        p=float(p),
        units=256,
        draws=10000,
    )


def temporal_reports(folder, extract_folder=None):
    config, gate = _replay_calibration(folder)
    floor = gate.threshold()
    rows = list(_read_log(folder / "temp-v3-paired.jsonl.gz"))
    _check_rows(rows, False)
    for r in rows:
        expected = (
            r["answer"] if r["margin"] >= floor and r["pmi"] >= config.tau_pmi else None
        )
        if expected != r["prediction"]:
            raise ValueError("Prediction differs from the frozen support rule")
    counts = primary_summary(rows)
    registered = [
        _contrast(rows, "omission", {"two_hop"}),
        _contrast(rows, "misbinding", {"unknown"}),
        _contrast(rows, "misbinding", {"delayed", "compare"}),
    ]
    out = None
    if extract_folder is not None:
        raw = list(_read_log(extract_folder / "extract-v3-paired.jsonl.gz"))
        _check_rows(raw, True)
        extracted = _event_metrics(extract_folder / "extract-v3-events.jsonl.gz")
        extract_counts = primary_summary(raw)
        registered.append(_contrast(raw, "omission", {"two_hop"}))
        out = dict(**extracted, strata=extract_counts)

    p_values = [r["p"] for r in registered]
    if len(p_values) == 3:
        p_values.append(1.0)  # No observed C_T4 yet. Keep family size four.
    adjusted = 0.0
    for rank, i in enumerate(np.argsort(p_values, kind="stable")):
        adjusted = max(adjusted, min(1.0, (4 - rank) * p_values[i]))
        if i < len(registered):
            registered[i]["p_holm"] = adjusted

    def significant(r):
        return r["ci95"][0] > 0 and r["p_holm"] < 0.05

    def rate(c, numerator="correct", denominator="n"):
        return c[numerator] / max(1, c[denominator])

    def far(panel, kind, noise):
        total = sum(
            (panel[f"{kind}/{noise}/{s}"] for s in ("retracted", "unknown")), Counter()
        )
        return rate(total, "false_accept")

    def cell(kind, level, stratum):
        return counts[f"{kind}/{level}/{stratum}"]

    hop = cell("omission", 0.1, "two_hop")
    measures = {
        "clean": all(rate(c) >= 0.99 for key, c in counts.items() if "/0.0/" in key)
        and far(counts, "omission", 0.0) <= 0.01,
        "omission": rate(hop, "correct_answered", "answered") >= 0.92
        and rate(hop, "answered") >= 0.78
        and far(counts, "omission", 0.1) <= 0.02
        and far(counts, "omission", 0.25) <= 0.05,
        "misbinding": rate(cell("misbinding", 0.1, "unknown"), "false_accept") <= 0.05
        and all(
            rate(cell("misbinding", 0.1, s)) >= 0.85 for s in ("delayed", "compare")
        ),
        "stable_symmetric": all(
            rate(c) >= 0.98 and rate(c, "answered") >= 0.99
            for key, c in counts.items()
            if key.split("/")[-1] in {"stable20", "stable50", "symmetric"}
        ),
    }
    support = config.digest()
    temp = dict(
        counts=counts,
        support_sha256=support,
        k=1,
        measured_worlds=256,
        thresholds=measures,
        contrasts=registered[:3],
        **{"pass": all(measures.values()) and all(map(significant, registered[:3]))},
    )
    if out is not None:
        peak = json.loads((extract_folder / "extract-v3-hardware.json").read_bytes())[
            "peak_reserved_bytes"
        ]
        hop = extract_counts["omission/0.1/two_hop"]
        out.update(
            support_sha256=support, contrast=registered[3], peak_reserved_bytes=peak
        )
        out["pass"] = (
            out["triplet_f1"] >= 0.85
            and out["linker_accuracy"] >= 0.9
            and rate(hop, "correct_answered", "answered") >= 0.9
            and rate(extract_counts["omission/0.0/two_hop"]) >= 0.8
            and far(extract_counts, "omission", 0.1) <= 0.05
            and peak is not None
            and 0 < peak <= 7.5 * 2**30
            and significant(registered[3])
        )
    return temp, out


def verify_temporal(folder):
    folder = Path(folder)
    if not (folder / "extract-v3-paired.jsonl.gz").exists():
        temp, _ = temporal_reports(folder)
        if temp["pass"]:
            raise ValueError("Missing extraction observations after qualifying temporal gate")
        extracted = {"pass": False, "status": "blocked_by_G-TEMP-v3"}
    else:
        temp, extracted = temporal_reports(folder, folder)
    for name, result in (("temp-v3.json", temp), ("extract-v3.json", extracted)):
        if result != json.loads((folder / name).read_bytes()):
            raise ValueError(f"Paired logs disagree with {name}")
    return {"G-TEMP-v3": temp["pass"], "G-EXTRACT-v3": extracted["pass"]}


def _write_extraction_rows(pending, reader, cache, tau_pmi, log):
    _fill_pmi(
        reader, [candidate for _, candidate in pending if candidate is not None], cache
    )
    for row, candidate in pending:
        if candidate is not None and candidate["pmi"] >= tau_pmi:
            row["prediction"] = candidate["answer"]
        log.write(json.dumps(row) + "\n")
    pending.clear()


def evaluate_extractor(worlds, model, out, support_dir):
    """Score only after ingestion. The extractor sees turn text and observation index."""
    from .natural_extractor import NaturalExtractor

    config = verify_support(support_dir)
    link_threshold = calibrate_links(
        partition(SEEDS[0], True, 128), model.vector, config.alpha_target
    )
    settings = json.loads((support_dir / "support-calibration.json").read_bytes())
    replay_gate = AdaptiveSupport(
        settings["margins"],
        config.alpha_target,
        negative_margins=settings["negative_margins"],
    )
    replay_gate.alpha = settings["alpha"]
    floor = replay_gate.threshold()
    pending, pmi_cache = [], {}
    import torch

    on_cuda = model.reader.device.type == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    with (
        gzip.open(out / "extract-v3-paired.jsonl.gz", "wt", encoding="utf-8") as log,
        gzip.open(out / "extract-v3-events.jsonl.gz", "wt", encoding="utf-8") as events,
    ):
        for w in worlds:
            if w["split"] != "test":
                continue
            for noise in (0.0, 0.1):
                rng = random.Random(f"{w['seed']}:{w['item']}:extract")
                store = BeliefStore(
                    settings["cumulative"],
                    tau_overwrite=config.tau_overwrite,
                    detect_conflicts=True,
                )
                linker = EntityLinker(model.vector, link_threshold)
                extractor = NaturalExtractor(model, linker, store)
                seen_texts = []
                for turn in w["turns"]:
                    text, tick = turn["text"], turn["observed"]
                    if rng.random() < noise:
                        store.mark_gap(tick, tick, linker.mentions(text, tick), text)
                        continue
                    seen_texts.append((tick, text))
                    previous_failures = extractor.failed
                    claims = extractor.ingest(text, tick)
                    if noise:
                        continue
                    event = dict(
                        seed=w["seed"],
                        item=w["item"],
                        observed=tick,
                        extracted=[[c.subject, c.relation, c.value] for c in claims],
                        failed=extractor.failed != previous_failures,
                        link=linker.resolve(turn["subject"], text, tick)
                        if turn["relation"] == "alias"
                        else None,
                    )
                    events.write(json.dumps(event) + "\n")
                search = NaturalTemporalSearch(
                    store, linker, model, settings["symmetric"]
                )
                flat_prompts, world_rows = [], []
                for q in w["queries"]:
                    candidate = None
                    try:
                        relations = {
                            c.relation
                            for c in store.claims.values()
                            if c.observed <= q["observed"]
                        }
                        plan = model.plan(q["question"], relations)
                        r = support_row(search, dict(q, plan=plan), None)
                        if r["available"] and r["margin"] >= floor:
                            candidate = r
                    except (KeyError, ValueError, TypeError, AttributeError):
                        pass
                    # Matched frozen-reader flat retrieval, without a bitemporal state.
                    qvec = linker.vector(q["question"])
                    available = [s for t, s in seen_texts if t <= q["observed"]]
                    top = sorted(
                        available,
                        key=lambda s: float(np.dot(qvec, linker.vector(s))),
                        reverse=True,
                    )[:3]
                    flat_prompts.append(
                        dict(question=q["question"], statement="\n".join(top))
                    )
                    row = dict(
                        k=1,
                        stratum=q["stratum"],
                        seed=w["seed"],
                        item=w["item"],
                        noise=noise,
                        noise_kind="omission",
                        prediction=None,
                        truth=q["truth"],
                    )
                    world_rows.append((row, candidate))
                completions = model.reader.generate_flat(flat_prompts, batch_size=16)
                for (row, candidate), raw in zip(world_rows, completions, strict=True):
                    comparison = raw["completion"].strip()
                    if comparison.casefold() == "unknown":
                        comparison = None
                    elif comparison.isdecimal():
                        comparison = int(comparison)
                    row["baseline"] = comparison
                    pending.append((row, candidate))
            if len(pending) >= 128:
                _write_extraction_rows(
                    pending, model.reader, pmi_cache, config.tau_pmi, log
                )
        _write_extraction_rows(pending, model.reader, pmi_cache, config.tau_pmi, log)
    peak_bytes = torch.cuda.max_memory_reserved() if on_cuda else None
    write_json(out / "extract-v3-hardware.json", dict(peak_reserved_bytes=peak_bytes))
    temp, extracted = temporal_reports(support_dir, out)
    write_json(support_dir / "temp-v3.json", temp)
    write_json(out / "extract-v3.json", extracted)


def _fit_temporal_calibration(out, model, cal, schema):
    # Noise assignment is independent of test and includes mixed negative cases.
    cal_specs = (
        (
            w,
            (0, 0.1, 0.25)[w["item"] % 3],
            ("omission", "misbinding")[w["item"] % 2],
            1,
            0,
        )
        for w in cal
    )
    calibration = list(_panel_rows(cal_specs, model, schema, threshold=0.0))
    config, gate = calibrate(calibration, SEEDS[0])
    config.save(out / "support-frozen.json")
    config = FrozenSupport.load(out / "support-frozen.json", config.digest())
    with gzip.open(
        out / "support-calibration-paired.jsonl.gz", "wt", encoding="utf-8"
    ) as log:
        for row in calibration:
            log.write(json.dumps(row) + "\n")
    write_json(
        out / "support-calibration.json", _calibration_state(config, gate, schema)
    )


def _test_rows(worlds, model, schema, config, floor, pmi_cache):
    rows = _panel_rows(
        checkpoints.test_specs(worlds), model, schema, config.tau_overwrite, pmi_cache
    )
    for row in rows:
        row["prediction"] = (
            row["answer"] if row["pmi"] >= config.tau_pmi and row["margin"] >= floor else None
        )
        yield row


def _blocks(work, seeds, test_n):
    for seed in seeds:
        worlds = iter(partition(seed, False, test_n))
        for offset in range(0, test_n, checkpoints.BLOCK_SIZE):
            path = work / f"seed-{seed}-offset-{offset:03d}.jsonl.gz"
            yield path, list(islice(worlds, checkpoints.BLOCK_SIZE)), offset


def _assemble_temporal(out, work, seeds, test_n, cal, identity):
    # Publish the report last; a retry rebuilds each final log from complete blocks.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        names = ("temp-v3-paired.jsonl.gz", "temp-v3-sensitivity.jsonl.gz", "natural_worlds.jsonl.gz")
        with (
            gzip.open(stage / names[0], "wt", encoding="utf-8") as primary,
            gzip.open(stage / names[1], "wt", encoding="utf-8") as secondary,
            gzip.open(stage / names[2], "wt", encoding="utf-8") as natural,
        ):
            for world in cal:
                natural.write(json.dumps(world) + "\n")
            for path, worlds, _ in _blocks(work, seeds, test_n):
                rows = checkpoints.load_block(path, worlds, identity)
                for world in worlds:
                    natural.write(json.dumps(world) + "\n")
                for row in rows:
                    target = primary if row["k"] == 1 else secondary
                    target.write(json.dumps(row) + "\n")
        for name in checkpoints.PREVIOUS_CAL:
            shutil.copyfile(out / name, stage / name)
        temp, _ = temporal_reports(stage)
        write_json(stage / "temp-v3.json", temp)
        for name in (*names, "temp-v3.json"):
            os.replace(stage / name, out / name)


def run(out, cal_n=128, test_n=256, seeds=SEEDS, k=1, device="cuda"):
    from .natural_extractor import FrozenLanguageModel
    from scripts.lock_phase3 import sha
    from scripts.verify_phase3 import require_stage_zero

    if tuple(seeds) != SEEDS or cal_n != 128 or test_n != 256 or k != 1:
        raise ValueError(
            "Primary design requires 128 Cal, 256 test, three registered seeds and k=1"
        )
    folder = require_stage_zero(out)
    lock = json.loads((folder / "lock_state.json").read_bytes())
    work = checkpoints.directory(out, lock, device)
    out.mkdir(parents=True, exist_ok=True)
    cal = list(partition(seeds[0], True, cal_n))
    schema = relation_schema(cal)
    model = None

    def get_model():
        nonlocal model
        if model is None:
            model = FrozenLanguageModel(device)
            model.link_threshold = calibrate_links(cal, model.vector)
        return model

    if (work / "calibration.zip").is_file():
        hashes = checkpoints.restore_calibration(out, work)
    elif any((out / name).exists() for name in checkpoints.PREVIOUS_CAL):
        hashes = {name: sha(out / name) for name in checkpoints.PREVIOUS_CAL}
        if device != "cuda" or hashes != checkpoints.PREVIOUS_CAL:
            raise ValueError("Existing calibration has no matching checkpoint or approved import")
        _replay_calibration(out)
        hashes = checkpoints.publish_calibration(out, out, work)
    else:
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp)
            _fit_temporal_calibration(stage, get_model(), cal, schema)
            _replay_calibration(stage)
            hashes = checkpoints.publish_calibration(stage, out, work)

    config, gate = _replay_calibration(out)
    identity = dict(lock=lock, device=str(device), calibration=hashes)
    pmi_cache = {}
    for path, worlds, offset in _blocks(work, seeds, test_n):
        if path.exists():
            rows = checkpoints.load_block(path, worlds, identity)
            for row in rows:
                if row["available"]:
                    key = (row["question"], row["statement"], str(row["answer"]))
                    pmi_cache[key] = row["pmi"]
            continue
        active = get_model()
        start = time.perf_counter()
        rows = list(_test_rows(worlds, active, schema, config, gate.threshold(), pmi_cache))
        checkpoints.save_block(path, rows, worlds, identity, time.perf_counter() - start)
        print(f"G-TEMP seed={worlds[0]['seed']} worlds={offset + len(worlds)}/{test_n} "
              f"block_seconds={time.perf_counter() - start:.2f}", flush=True)

    _assemble_temporal(out, work, seeds, test_n, cal, identity)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cal-n", type=int, default=128)
    p.add_argument("--test-n", type=int, default=256)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    run(a.out, a.cal_n, a.test_n, a.seeds, device=a.device)
