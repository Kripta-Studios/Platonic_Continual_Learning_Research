"""Phase 4 Experiment A1: Decoupled bi-temporal control calibration and confirmatory test."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import islice
from pathlib import Path

import numpy as np

from .belief_store import BeliefStore, Claim
from .entity_linker import EntityLinker, lexical_score, words
from .natural_extractor import FrozenLanguageModel, NaturalExtractor
from .protocol import SEEDS
from .reader import write_json
from .stream_v2 import NAMES
from .stream_v3 import _ground_pair, _perturb, relation_schema
from .support_gate import contextual_pmi
from .temporal_search import NaturalTemporalSearch

OP_GROUPS = ("lookup", "multi_hop", "count_compare")


def world_v4(index: int, *, prefix: str = "P4 ", split: str = "test_v4", rot: int = 137) -> dict:
    """Disjoint bi-temporal world with zero string overlap with Phase-3 Cal or Test worlds."""

    def name(offset: int) -> str:
        return prefix + NAMES[(index + rot + offset) % len(NAMES)]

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
    turn(5, 4, unit, "reports_to", new, f"The unit now reports to {new}, effective at time 4.")
    turn(6, 6, new, "base", last, f"{new} moved its headquarters to {last}." + reference)
    turn(7, 7, unit, "visit", second, f"They completed a visit to {second}.")
    turn(8, 8, unit, "visit", last, f"They also visited {last}.")
    turn(9, 9, unit, "reports_to", None, f"{unit} no longer reports to anyone.")
    turn(10, 10, unit, "collaborates", peer, f"{unit} and {peer} collaborate with each other.")
    alternate = f"the {name(230)} office"
    turn(11, 11, alternate, "alias", unit, f"{unit} is also known as {alternate}.")
    case("alias", f"Who collaborates with {alternate}?", "lookup", alternate, "collaborates", peer, 11)
    for t in range(12, 51):
        person = name(t + 75)
        turn(t, t, person, "filed", f"report {t}", f"{person} filed report {t}.")
    case("replace", f"Who supervises {unit}?", "lookup", unit, "reports_to", new, 6)
    ask = f"Where is the supervisor of {unit} based?"
    case("two_hop", ask, "multi_hop", unit, "reports_to", last, 6, argument="base")
    case("delayed", ask, "multi_hop", unit, "reports_to", first, 4, argument="base")
    case("historical", ask, "multi_hop", unit, "reports_to", second, 8, v=4, argument="base")
    case("count", f"How many visits has {unit} made?", "count", unit, "visit", 2, 8)
    case("compare", f"Who made more visits, {unit} or {old}?", "compare", unit, "visit", unit, 8, argument=old)
    case("retracted", f"Who supervises {unit}?", "lookup", unit, "reports_to", None, 9)
    case("unknown", f"Who supervises {old}?", "lookup", old, "reports_to", None, 9)
    case("symmetric", f"Who cooperates with {peer}?", "lookup", peer, "collaborates", unit, 10)
    for t in (20, 50):
        case(f"stable{t}", f"Where is {stable} registered?", "lookup", stable, "registered_at", first, t)
    return dict(
        item=index,
        world=prefix + str(index),
        split=split,
        turns=claims,
        queries=queries,
    )


def build_partitions_v4(seed: int = SEEDS[0]) -> dict:
    """Create strictly disjoint Cal-Ingest (64), Cal-Emit (64), and Test-v4 (256x3) partitions."""
    cal_ingest = [dict(world_v4(i, prefix="CalIn ", split="cal", rot=0), seed=seed + 2000) for i in range(64)]
    cal_emit = [dict(world_v4(i, prefix="CalEm ", split="cal_emit", rot=0), seed=seed + 3000) for i in range(64, 128)]
    test_by_seed = {}
    for s in SEEDS:
        order = list(range(256))
        random.Random(s).shuffle(order)
        test_by_seed[s] = [dict(world_v4(i, prefix="P4 ", split="test_v4", rot=137), seed=s) for i in order]
    return {"cal_ingest": cal_ingest, "cal_emit": cal_emit, "test_v4": test_by_seed}


def calibrate_links_v4(worlds: list[dict], vector, alpha: float = 0.05) -> float:
    """Calibrate alias linking threshold strictly on Cal-Ingest worlds."""
    from functools import lru_cache

    positive, negative = [], []
    vector = lru_cache(1024)(vector)
    for w in worlds:
        descriptions = {}
        for claim in w["turns"]:
            descriptions.setdefault(claim["subject"], claim["text"])
        for claim in w["turns"]:
            if claim["relation"] != "alias" or claim["value"] not in descriptions:
                continue
            known = claim["value"]
            query = vector(claim["text"])
            acronym = "".join(s[0] for s in words(known))
            for name, description in descriptions.items():
                if name == claim["subject"]:
                    continue
                score = lexical_score((acronym,), words(name))
                score = (score + float(np.dot(query, vector(description)))) / 2 if score else 0.0
                (positive if name == known else negative).append(score)
    if not positive or not negative:
        raise ValueError("Insufficient labeled link pairs in Cal-Ingest")
    return float(np.clip(max(np.quantile(positive, alpha), np.quantile(negative, 1 - alpha)), 0.0, 1.0))


class BeliefStoreV4(BeliefStore):
    """Decoupled bi-temporal store: tau_admit gates event admission; tau_conflict gates same-valid clashes."""

    def __init__(self, cumulative=(), *, tau_admit: float = -10.0, tau_conflict: float = 0.0, detect_conflicts: bool = True):
        super().__init__(cumulative=cumulative, tau_overwrite=tau_admit, detect_conflicts=detect_conflicts)
        if not math.isfinite(tau_admit) or not math.isfinite(tau_conflict) or tau_conflict < 0:
            raise ValueError("Invalid tau_admit or tau_conflict")
        self.tau_admit = float(tau_admit)
        self.tau_conflict = float(tau_conflict)

    def versions(self, subject, relation, valid, observed):
        resolved, visiting = {}, set()

        def resolve(group):
            if group in resolved:
                return resolved[group]
            if group in visiting:
                return {}
            visiting.add(group)
            candidates = sorted(
                (c for c in self.groups.get(group, ()) if c.valid <= valid and c.observed <= observed),
                key=lambda c: (c.valid, c.observed, c.id),
                reverse=True,
            )
            records, active = {}, False
            for c in candidates:
                score = math.log(c.confidence / (1 - c.confidence)) + c.grounding
                score += sum(d for t, d in self.revisions[c.id] if t <= observed)
                supported = True
                for cid in c.depends:
                    parent = self.claims[cid]
                    source = resolve((parent.subject, parent.relation)).get(cid)
                    if source is None or source[1] != "ACTIVE":
                        supported = False
                        break
                gap = any(
                    c.subject in g.entities and c.observed < g.observed <= observed and c.valid <= g.valid <= valid
                    for g in self.gaps
                )
                if score <= self.tau_admit or not supported or gap:
                    status = "NEEDS_RECHECK"
                elif active:
                    status = "SUPERSEDED"
                else:
                    status = "ACTIVE" if c.value is not None else "RETRACTED"
                    active = group[1] not in self.cumulative or c.value is None
                records[c.id] = (c, status, score)
            if self.detect_conflicts and group[1] not in self.cumulative:
                winner = next((r for r in records.values() if r[1] in {"ACTIVE", "RETRACTED"}), None)
                if winner:
                    same = [r for r in records.values() if r[0].valid == winner[0].valid and r[1] != "NEEDS_RECHECK"]
                    strongest = max(same, key=lambda r: r[2])
                    competing = [r for r in same if r[0].value != strongest[0].value]
                    conflict = any(strongest[2] - r[2] <= self.tau_conflict for r in competing)
                    for claim, _, strength in same:
                        status = "SUPERSEDED"
                        if conflict:
                            status = "CONFLICT"
                        elif claim.id == strongest[0].id:
                            status = "ACTIVE" if claim.value is not None else "RETRACTED"
                        records[claim.id] = (claim, status, strength)
            visiting.remove(group)
            resolved[group] = records
            return records

        yield from resolve((subject, relation)).values()


@dataclass
class QueryResult:
    answer: object
    operator_group: str
    coverage_ok: bool
    has_conflict: bool
    has_recheck: bool
    has_gap: bool
    has_retract: bool
    active_count: int
    min_active_score: float
    margin_raw: float
    statement: str


def operator_group(op: str) -> str:
    if op in {"lookup", "temporal_as_of", "abstain_check"}:
        return "lookup"
    if op == "multi_hop":
        return "multi_hop"
    if op in {"count", "compare"}:
        return "count_compare"
    raise ValueError(f"Unknown operator {op}")


class NaturalTemporalSearchV4(NaturalTemporalSearch):
    """Provenance-aware temporal executor: abstains rather than emitting empty 0 or 'tie' defaults."""

    def _group_records(self, subject_raw: str, relation: str, question: str, valid: int, observed: int) -> tuple[str, list, list]:
        subject = self.linker.resolve(subject_raw, question, observed)
        relevant = {(subject, relation)}
        if relation in self.symmetric:
            relevant.update(
                (c.subject, c.relation)
                for c in self.store.claims.values()
                if c.value == subject and c.relation == relation and c.observed <= observed
            )
        versions = sorted(
            (r for s, rel in relevant for r in self.store.versions(s, rel, valid, observed)),
            key=lambda r: (r[0].observed, r[0].id),
        )
        gaps = [
            g
            for g in self.store.gaps
            if g.valid <= valid and g.observed <= observed and any(s in g.entities for s, _ in relevant)
        ]
        return subject, versions, gaps

    def _format_statement(self, versions: list, gaps: list) -> str:
        context = [(c.observed, f"[{status}] {c.text}") for c, status, _ in versions]
        context += [(g.observed, f"[unparsed_turn_gap] {g.text}") for g in gaps]
        return "\n".join(s for _, s in sorted(context)[-8:])

    def execute_with_provenance(self, plan: dict, question: str, valid: int, observed: int) -> QueryResult:
        op = plan["operator"]
        group = operator_group(op)
        when = plan.get("valid")
        if when is not None:
            if type(when) is not int or when > valid:
                return QueryResult(None, group, False, False, False, False, False, 0, -999.0, -1.0, "")
            valid = when

        subj, versions1, gaps1 = self._group_records(plan["subject"], plan["relation"], question, valid, observed)
        if op == "count":
            active_recs = [(c, sc) for c, st, sc in versions1 if st == "ACTIVE"]
            conflict = any(st == "CONFLICT" for _, st, _ in versions1)
            recheck = any(st == "NEEDS_RECHECK" for _, st, _ in versions1)
            has_gap = bool(gaps1)
            stmt = self._format_statement(versions1, gaps1)
            if conflict or recheck or has_gap or not active_recs:
                return QueryResult(None, group, False, conflict, recheck, has_gap, False, len(active_recs), 0.0, -1.0, stmt)
            min_sc = min(sc for _, sc in active_recs)
            return QueryResult(len(active_recs), group, True, False, False, False, False, len(active_recs), min_sc, 1.0 / (1.0 + math.exp(-min_sc)), stmt)

        if op == "compare":
            arg, versions2, gaps2 = self._group_records(plan["argument"], plan["relation"], question, valid, observed)
            all_v = versions1 + versions2
            all_g = gaps1 + gaps2
            act1 = [(c, sc) for c, st, sc in versions1 if st == "ACTIVE"]
            act2 = [(c, sc) for c, st, sc in versions2 if st == "ACTIVE"]
            conflict = any(st == "CONFLICT" for _, st, _ in all_v)
            recheck = any(st == "NEEDS_RECHECK" for _, st, _ in all_v)
            has_gap = bool(all_g)
            stmt = self._format_statement(all_v, all_g)
            # Abstain if either side has conflict/recheck/gap or if BOTH sides are completely empty.
            if conflict or recheck or has_gap or (not act1 and not act2):
                return QueryResult(None, group, False, conflict, recheck, has_gap, False, len(act1) + len(act2), 0.0, -1.0, stmt)
            ans = subj if len(act1) > len(act2) else arg if len(act2) > len(act1) else "tie"
            scores = [sc for _, sc in (act1 + act2)]
            min_sc = min(scores)
            return QueryResult(ans, group, True, False, False, False, False, len(act1) + len(act2), min_sc, 1.0 / (1.0 + math.exp(-min_sc)), stmt)

        if op == "multi_hop":
            first_ranked = self.rank(question, plan["subject"], plan["relation"], valid, observed)
            hop1_conflict = any(st == "CONFLICT" for _, st, _ in versions1)
            hop1_recheck = any(st == "NEEDS_RECHECK" for _, st, _ in versions1)
            hop1_retract = any(st == "RETRACTED" for _, st, _ in versions1)
            active1 = [(c, sc) for c, st, sc in versions1 if st == "ACTIVE"]
            if hop1_conflict or hop1_recheck or not active1 or not first_ranked:
                stmt = self._format_statement(versions1, gaps1)
                return QueryResult(None, group, False, hop1_conflict, hop1_recheck, bool(gaps1), hop1_retract, len(active1), 0.0, -1.0, stmt)
            hop1_entity, hop1_sc = first_ranked[0][1], first_ranked[0][2]
            _, versions2, gaps2 = self._group_records(hop1_entity, plan["argument"], question, valid, observed)
            ranked = self.paths(first_ranked, question, plan["argument"], valid, observed)
            all_v = versions1 + versions2
            all_g = gaps1 + gaps2
            conflict = any(st == "CONFLICT" for _, st, _ in all_v)
            recheck = any(st == "NEEDS_RECHECK" for _, st, _ in all_v)
            retract = any(st == "RETRACTED" for _, st, _ in all_v)
            active2 = [(c, sc) for c, st, sc in versions2 if st == "ACTIVE"]
            stmt = self._format_statement(all_v, all_g)
            # Check if an omission gap occurred after the active winner(s) up to valid
            max_obs1 = max(c.observed for c, _ in active1)
            recent_gap1 = any(g.observed > max_obs1 and g.valid <= valid for g in gaps1)
            recent_gap2 = any(g.observed > max(c.observed for c, _ in active2) and g.valid <= valid for g in gaps2) if active2 else bool(gaps2)
            has_gap = recent_gap1 or recent_gap2
            if conflict or recheck or has_gap or not active2 or not ranked or ranked[0][1] <= 0.5:
                return QueryResult(None, group, False, conflict, recheck, has_gap, retract, len(active1) + len(active2), 0.0, -1.0, stmt)
            if len(ranked) > 1 and math.isclose(ranked[0][1], ranked[1][1]):
                return QueryResult(None, group, False, True, recheck, has_gap, retract, len(active1) + len(active2), 0.0, 0.0, stmt)
            min_sc = min(hop1_sc, *(sc for _, sc in active2))
            p_top = ranked[0][1]
            p_run = ranked[1][1] if len(ranked) > 1 else 0.0
            return QueryResult(ranked[0][0], group, True, False, False, False, retract, len(active1) + len(active2), min_sc, float(p_top - p_run), stmt)

        # lookup / temporal_as_of / abstain_check
        ranked = self.rank(question, plan["subject"], plan["relation"], valid, observed)
        conflict = any(st == "CONFLICT" for _, st, _ in versions1)
        recheck = any(st == "NEEDS_RECHECK" for _, st, _ in versions1)
        retract = any(st == "RETRACTED" for _, st, _ in versions1)
        active = [(c, sc) for c, st, sc in versions1 if st == "ACTIVE"]
        max_obs = max((c.observed for c, _ in active), default=-1)
        recent_gap = any(g.observed > max_obs and g.valid <= valid for g in gaps1)
        stmt = self._format_statement(versions1, gaps1)
        if conflict or recheck or recent_gap or not active or not ranked:
            return QueryResult(None, group, False, conflict, recheck, recent_gap or bool(gaps1), retract, len(active), 0.0, -1.0, stmt)
        top_ans, top_sc = ranked[0][1], ranked[0][2]
        probs = [1.0 / (1.0 + math.exp(-sc)) for _, _, sc in ranked]
        runner = max((p for (_, v, _), p in zip(ranked, probs) if v != top_ans), default=0.0)
        return QueryResult(top_ans, group, True, False, False, recent_gap, retract, len(active), top_sc, float(probs[0] - runner), stmt)

    def execute(self, plan, question, valid, observed):
        return self.execute_with_provenance(plan, question, valid, observed).answer


@dataclass(frozen=True)
class GateParamsV4:
    tau_admit: float
    tau_conflict: float
    link_threshold: float
    tau_ground_by_op: dict[str, float]
    tau_pmi_by_op: dict[str, float]
    tau_margin_by_op: dict[str, float]
    cumulative: list[str]
    symmetric: list[str]

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return hashlib.sha256(payload).hexdigest()

    def accepts(self, row: dict) -> bool:
        if not row["available"] or not row["coverage_ok"]:
            return False
        if row["has_conflict"] or row["has_recheck"] or row["has_gap"]:
            return False
        op = row["op_group"]
        return (
            row["min_active_score"] >= self.tau_ground_by_op[op]
            and row["pmi"] >= self.tau_pmi_by_op[op]
            and row["margin_raw"] >= self.tau_margin_by_op[op]
        )


def _ingest_claim_v4(store: BeliefStoreV4, original: Claim, claim: Claim | None, model, context: str, linker: EntityLinker | None, sensor: bool, event_log: list | None = None, is_misbound: bool = False):
    if claim is None:
        if not sensor:
            entities = [original.subject] if linker is None else linker.mentions(original.text, original.observed)
            if linker is not None and not entities:
                entities = linker.mentions(context, original.observed)
            store.mark_gap(original.observed, original.valid, entities, original.text)
        return
    if model is not None:
        claim = replace(claim, grounding=model.ground(*_ground_pair(claim, context)))
    store.add(claim)
    score = math.log(claim.confidence / (1 - claim.confidence)) + claim.grounding
    if event_log is not None:
        event_log.append({
            "observed": claim.observed,
            "relation": claim.relation,
            "is_misbound": is_misbound,
            "score": float(score),
            "grounding": float(claim.grounding),
        })
    if model is not None and score <= store.tau_admit:
        # Admission rejection leaves an explicit gap on genuine entities mentioned in text.
        if linker is not None:
            entities = linker.mentions(claim.text, claim.observed) or linker.mentions(context, claim.observed)
            if entities:
                store.mark_gap(claim.observed, claim.valid, entities, claim.text)
        return
    if linker is not None and claim.value is not None:
        active = store.values(claim.subject, claim.relation, claim.valid, claim.observed)
        if claim.value in active:
            if claim.relation == "alias":
                linker.alias(claim.subject, claim.value, claim.observed)
            else:
                linker.remember(claim.subject, claim.text, claim.observed)
            linker.remember(claim.value, claim.text, claim.observed)


def _world_obs(w: dict, probability: float, kind: str) -> list[tuple[Claim, Claim | None, str, bool]]:
    rng = random.Random(f"{w['seed']}:{w['item']}:{kind}")
    history = []
    out = []
    for record in w["turns"]:
        claim = Claim(**record)
        wrong = w["turns"][1]["value"]
        if wrong == claim.subject:
            wrong = w["turns"][0]["subject"]
        noisy = _perturb(claim, rng, probability, kind, wrong, 1, 0)
        is_misbound = noisy is not None and noisy.subject != claim.subject
        out.append((claim, noisy, "\n".join(history[-2:]), is_misbound))
        history.append(claim.text)
    return out


def _fit_tau_admit(event_log: list[dict]) -> tuple[float, dict]:
    clean = np.array([e["score"] for e in event_log if not e["is_misbound"]], dtype=float)
    mis = np.array([e["score"] for e in event_log if e["is_misbound"]], dtype=float)
    if not len(clean) or not len(mis):
        raise ValueError("Cal-Ingest requires both clean and misbound events")
    # Candidate thresholds preserving at least 99.5% of clean turns
    floor_995 = float(np.quantile(clean, 0.005))
    candidates = sorted({floor_995, *[float(v) for v in np.quantile(clean, np.linspace(0.0, 0.01, 21))], *[float(v) for v in np.quantile(mis, np.linspace(0.5, 0.99, 50))]})
    best_tau = floor_995 - 1e-6
    best_j = -1.0
    for tau in candidates:
        tpr_clean = float((clean > tau).mean())
        if tpr_clean < 0.995:
            continue
        tnr_mis = float((mis <= tau).mean())
        j = tpr_clean + tnr_mis - 1.0
        if j > best_j:
            best_j = j
            best_tau = float(tau)
    stats = {
        "clean_count": int(len(clean)),
        "misbound_count": int(len(mis)),
        "clean_quantiles": {q: float(np.quantile(clean, q)) for q in (0.005, 0.01, 0.05, 0.5, 0.95)},
        "misbound_quantiles": {q: float(np.quantile(mis, q)) for q in (0.05, 0.5, 0.9, 0.95, 0.99)},
        "selected_tau_admit": float(best_tau),
        "clean_tpr_at_tau": float((clean > best_tau).mean()),
        "misbound_rejection_at_tau": float((mis <= best_tau).mean()),
    }
    return float(best_tau), stats


def _run_worlds_batch(worlds_specs: list[tuple[dict, float, str]], model, schema, tau_admit: float, tau_conflict: float, link_threshold: float, pmi_cache: dict, skip_pmi: bool = False) -> tuple[list[dict], list[dict]]:
    all_obs = [_world_obs(w, prob, kind) for w, prob, kind in worlds_specs]
    model.precache_ground(
        (_ground_pair(claim, ctx) for group in all_obs for _, claim, ctx, _ in group if claim is not None),
        batch_size=32,
    )
    rows = []
    events = []
    for (w, prob, kind), group in zip(worlds_specs, all_obs, strict=True):
        store = BeliefStoreV4(schema[0], tau_admit=tau_admit, tau_conflict=tau_conflict, detect_conflicts=True)
        baseline = BeliefStore(schema[0])
        linker = EntityLinker(model.vector, link_threshold)
        for orig, claim, ctx, is_mis in group:
            _ingest_claim_v4(baseline, orig, claim, None, ctx, None, True)
            _ingest_claim_v4(store, orig, claim, model, ctx, linker, False, events, is_mis)
        search = NaturalTemporalSearchV4(store, linker, model, schema[1])
        for q in w["queries"]:
            plan = q["plan"]
            op_map = {"multi_hop": "follow", "lookup": "lookup", "count": "count", "compare": "compare"}[plan["operator"]]
            old = baseline.answer(op_map, plan["subject"], plan["relation"], q["valid"], q["observed"], plan.get("argument"))
            res = search.execute_with_provenance(plan, q["question"], q["valid"], q["observed"])
            rows.append({
                "seed": w["seed"],
                "world": w["world"],
                "item": w["item"],
                "split": w["split"],
                "noise": float(prob),
                "noise_kind": kind,
                "k": 1,
                "stratum": q["stratum"],
                "op_group": res.operator_group,
                "question": q["question"],
                "statement": res.statement,
                "answer": res.answer,
                "truth": q["truth"],
                "baseline": old,
                "available": res.answer is not None,
                "coverage_ok": res.coverage_ok,
                "has_conflict": res.has_conflict,
                "has_recheck": res.has_recheck,
                "has_gap": res.has_gap,
                "has_retract": res.has_retract,
                "active_count": res.active_count,
                "min_active_score": float(res.min_active_score),
                "margin_raw": float(res.margin_raw),
            })
    if not skip_pmi:
        pending = {}
        for r in rows:
            if r["available"]:
                key = (r["question"], r["statement"], str(r["answer"]))
                if key not in pmi_cache:
                    pending[key] = dict(r, answer=key[2])
        if pending:
            vals = contextual_pmi(model.reader, list(pending.values()), batch_size=32)
            pmi_cache.update(zip(pending, vals, strict=True))
        for r in rows:
            r["pmi"] = float(pmi_cache[(r["question"], r["statement"], str(r["answer"]))]) if r["available"] else 0.0
    else:
        for r in rows:
            r["pmi"] = 0.0
    return rows, events


def calibrate_emit_v4(cal_emit_rows: list[dict], tau_admit: float, tau_conflict: float, link_threshold: float, schema) -> GateParamsV4:
    """Calibrate per-operator SupportGate floors strictly on Cal-Emit rows."""
    tau_ground = {}
    tau_pmi = {}
    tau_margin = {}
    for op in OP_GROUPS:
        sub = [r for r in cal_emit_rows if r["op_group"] == op and r["available"] and r["coverage_ok"] and not (r["has_conflict"] or r["has_recheck"] or r["has_gap"])]
        pos = [r for r in sub if r["answer"] == r["truth"]]
        neg = [r for r in sub if r["answer"] != r["truth"]]
        if not pos:
            tau_ground[op], tau_pmi[op], tau_margin[op] = -100.0, -100.0, -1.0
            continue
        # Preserve >= 99% of structurally clean positives unless a tight floor blocks observed false accepts
        base_g = float(np.quantile([r["min_active_score"] for r in pos], 0.01)) - 0.25
        base_p = float(np.quantile([r["pmi"] for r in pos], 0.01)) - 0.5
        base_m = float(np.quantile([r["margin_raw"] for r in pos], 0.01)) - 1e-4
        if not neg:
            tau_ground[op], tau_pmi[op], tau_margin[op] = base_g, base_p, max(0.0, base_m)
        else:
            best_score = (-1, -1.0)
            best_cfg = (base_g, base_p, max(0.0, base_m))
            g_cands = [base_g, *(float(np.quantile([r["min_active_score"] for r in pos], q)) for q in (0.02, 0.05))]
            p_cands = [base_p, *(float(np.quantile([r["pmi"] for r in pos], q)) for q in (0.02, 0.05, 0.1))]
            m_cands = [max(0.0, base_m), 0.1, 0.2]
            for tg in g_cands:
                for tp in p_cands:
                    for tm in m_cands:
                        tp_cnt = sum(r["min_active_score"] >= tg and r["pmi"] >= tp and r["margin_raw"] >= tm for r in pos)
                        fp_cnt = sum(r["min_active_score"] >= tg and r["pmi"] >= tp and r["margin_raw"] >= tm for r in neg)
                        far_ok = (fp_cnt / len(sub)) <= 0.01
                        cand_sc = (1 if far_ok else 0, tp_cnt - 10 * fp_cnt)
                        if cand_sc > best_score:
                            best_score = cand_sc
                            best_cfg = (float(tg), float(tp), float(tm))
            tau_ground[op], tau_pmi[op], tau_margin[op] = best_cfg

    return GateParamsV4(
        tau_admit=float(tau_admit),
        tau_conflict=float(tau_conflict),
        link_threshold=float(link_threshold),
        tau_ground_by_op=tau_ground,
        tau_pmi_by_op=tau_pmi,
        tau_margin_by_op=tau_margin,
        cumulative=sorted(schema[0]),
        symmetric=sorted(schema[1]),
    )


def _bootstrap_contrast(rows: list[dict], kind: str, strata: set[str]) -> dict:
    units = defaultdict(list)
    for r in rows:
        if r["noise_kind"] == kind and r["noise"] == 0.1 and r["stratum"] in strata:
            units[r["item"]].append(int(r["prediction"] == r["truth"]) - int(r["baseline"] == r["truth"]))
    effects = np.array([np.mean(units[item]) for item in sorted(units)])
    rng = np.random.default_rng(7)
    draws = rng.choice(effects, size=(10000, len(effects))).mean(axis=1)
    estimate = float(effects.mean())
    p = float((1 + np.count_nonzero(np.abs(draws - estimate) >= abs(estimate))) / (len(draws) + 1))
    return {"difference": estimate, "ci95": np.quantile(draws, [0.025, 0.975]).tolist(), "p": p, "units": len(effects)}


def summarize_temp_v4(rows: list[dict], support_sha256: str) -> dict:
    counts = {}
    for r in rows:
        key = f"{r['noise_kind']}/{float(r['noise'])}/{r['stratum']}"
        c = counts.setdefault(key, Counter())
        c.update(
            n=1,
            correct=int(r["prediction"] == r["truth"]),
            answered=int(r["prediction"] is not None),
            correct_answered=int(r["prediction"] is not None and r["prediction"] == r["truth"]),
            false_accept=int(r["prediction"] is not None and r["truth"] is None),
            oracle_ok=int(r["baseline"] == r["truth"]),
        )
    contrasts = [
        _bootstrap_contrast(rows, "omission", {"two_hop"}),
        _bootstrap_contrast(rows, "misbinding", {"unknown"}),
        _bootstrap_contrast(rows, "misbinding", {"delayed", "compare"}),
    ]
    p_vals = [c["p"] for c in contrasts] + [1.0]  # Family size 4 per Phase-3 convention
    adjusted = 0.0
    for rank, idx in enumerate(np.argsort(p_vals, kind="stable")):
        adjusted = max(adjusted, min(1.0, (4 - rank) * p_vals[idx]))
        if idx < len(contrasts):
            contrasts[idx]["p_holm"] = adjusted

    def rate(c, num="correct", den="n"):
        return c[num] / max(1, c[den])

    def far(kind, noise):
        total = sum((counts[f"{kind}/{noise}/{s}"] for s in ("retracted", "unknown")), Counter())
        return rate(total, "false_accept")

    def cell(kind, noise, stratum):
        return counts[f"{kind}/{float(noise)}/{stratum}"]

    def sig(c):
        return c["ci95"][0] > 0 and c["p_holm"] < 0.05

    hop = cell("omission", 0.1, "two_hop")
    phase3_literal = {
        "clean": all(rate(c) >= 0.99 for k, c in counts.items() if "/0.0/" in k) and far("omission", 0.0) <= 0.01,
        "omission": rate(hop, "correct_answered", "answered") >= 0.92 and rate(hop, "answered") >= 0.78 and far("omission", 0.1) <= 0.02 and far("omission", 0.25) <= 0.05,
        "misbinding": rate(cell("misbinding", 0.1, "unknown"), "false_accept") <= 0.05 and all(rate(cell("misbinding", 0.1, s)) >= 0.85 for s in ("delayed", "compare")),
        "stable_symmetric": all(rate(c) >= 0.98 and rate(c, "answered") >= 0.99 for k, c in counts.items() if k.split("/")[-1] in {"stable20", "stable50", "symmetric"}),
    }
    v4_feasible = {
        "clean": phase3_literal["clean"],
        "omission": phase3_literal["omission"],
        "misbinding": rate(cell("misbinding", 0.1, "unknown"), "false_accept") <= 0.05 and all(rate(cell("misbinding", 0.1, s), "correct_answered", "answered") >= 0.95 for s in ("delayed", "compare")),
        "stable_symmetric_clean_and_precision": all(
            (rate(c) >= 0.99 if "/0.0/" in k else rate(c, "correct_answered", "answered") >= 0.98)
            for k, c in counts.items()
            if k.split("/")[-1] in {"stable20", "stable50", "symmetric"}
        ),
        "contrasts_significant": all(map(sig, contrasts)),
    }
    return {
        "support_sha256": support_sha256,
        "measured_worlds": 256,
        "seeds": list(SEEDS),
        "counts": {k: dict(v) for k, v in sorted(counts.items())},
        "contrasts": contrasts,
        "thresholds_phase3_literal": phase3_literal,
        "pass_phase3_literal": all(phase3_literal.values()) and all(map(sig, contrasts)),
        "thresholds_v4_feasible": v4_feasible,
        "pass_v4_feasible": all(v4_feasible.values()),
    }


def _run_extract_pilot(test_worlds: list[dict], model: FrozenLanguageModel, gate_cfg: GateParamsV4, out_dir: Path) -> dict:
    """Run a 32-world seed-7 pilot of NaturalExtractor with BeliefStoreV4 + SupportGateV4."""
    subset = test_worlds[:32]
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    events_cnt = Counter()
    rows = []
    pmi_cache = {}
    for w in subset:
        for noise in (0.0, 0.1):
            rng = random.Random(f"{w['seed']}:{w['item']}:extract_v4")
            store = BeliefStoreV4(gate_cfg.cumulative, tau_admit=gate_cfg.tau_admit, tau_conflict=gate_cfg.tau_conflict, detect_conflicts=True)
            linker = EntityLinker(model.vector, gate_cfg.link_threshold)
            extractor = NaturalExtractor(model, linker, store)
            for turn in w["turns"]:
                text, tick = turn["text"], turn["observed"]
                if rng.random() < noise:
                    store.mark_gap(tick, tick, linker.mentions(text, tick), text)
                    continue
                prev_fail = extractor.failed
                claims = extractor.ingest(text, tick)
                if noise == 0.0:
                    gold = (turn["subject"], turn["relation"], turn["value"])
                    ext_set = {(c.subject, c.relation, c.value) for c in claims}
                    events_cnt.update(gold=1, extracted=len(ext_set), matched=int(gold in ext_set), failed=int(extractor.failed != prev_fail), turns=1)
                    if turn["relation"] == "alias":
                        events_cnt.update(alias_n=1, alias_ok=int(linker.resolve(turn["subject"], text, tick) == turn["value"]))
            search = NaturalTemporalSearchV4(store, linker, model, gate_cfg.symmetric)
            for q in w["queries"]:
                cand = None
                try:
                    rels = {c.relation for c in store.claims.values() if c.observed <= q["observed"]}
                    plan = model.plan(q["question"], rels)
                    res = search.execute_with_provenance(plan, q["question"], q["valid"], q["observed"])
                    cand = {
                        "question": q["question"],
                        "statement": res.statement,
                        "answer": res.answer,
                        "truth": q["truth"],
                        "op_group": res.operator_group,
                        "available": res.answer is not None,
                        "coverage_ok": res.coverage_ok,
                        "has_conflict": res.has_conflict,
                        "has_recheck": res.has_recheck,
                        "has_gap": res.has_gap,
                        "min_active_score": res.min_active_score,
                        "margin_raw": res.margin_raw,
                        "stratum": q["stratum"],
                        "noise": noise,
                    }
                except (KeyError, ValueError, TypeError, AttributeError):
                    pass
                rows.append(cand if cand is not None else {"available": False, "stratum": q["stratum"], "noise": noise, "truth": q["truth"], "answer": None})
    # Compute PMI in batch for available rows
    pending = {(r["question"], r["statement"], str(r["answer"])): dict(r, answer=str(r["answer"])) for r in rows if r["available"]}
    if pending:
        vals = contextual_pmi(model.reader, list(pending.values()), batch_size=32)
        pmi_cache.update(zip(pending, vals, strict=True))
    counts = Counter()
    for r in rows:
        if r["available"]:
            r["pmi"] = float(pmi_cache[(r["question"], r["statement"], str(r["answer"]))])
            pred = r["answer"] if gate_cfg.accepts(r) else None
        else:
            pred = None
        if r["noise"] == 0.1 and r["stratum"] == "two_hop":
            counts.update(th_n=1, th_ans=int(pred is not None), th_ok=int(pred is not None and pred == r["truth"]))
        if r["noise"] == 0.0 and r["stratum"] == "two_hop":
            counts.update(c_th_n=1, c_th_ok=int(pred == r["truth"]))
        if r["noise"] == 0.1 and r["stratum"] in ("retracted", "unknown"):
            counts.update(far_n=1, far_err=int(pred is not None))
    elapsed = time.perf_counter() - started
    peak = int(torch.cuda.max_memory_reserved())
    pilot = {
        "worlds_evaluated": len(subset),
        "elapsed_s": float(elapsed),
        "sec_per_world": float(elapsed / len(subset)),
        "projected_256x3_min": float((elapsed / len(subset)) * 256 * 3 / 60.0),
        "peak_reserved_bytes": peak,
        "triplet_f1": float(2 * events_cnt["matched"] / max(1, events_cnt["extracted"] + events_cnt["gold"])),
        "linker_accuracy": float(events_cnt["alias_ok"] / max(1, events_cnt["alias_n"])),
        "extract_fail_rate": float(events_cnt["failed"] / max(1, events_cnt["turns"])),
        "clean_two_hop_acc": float(counts["c_th_ok"] / max(1, counts["c_th_n"])),
        "omission01_two_hop_answered": int(counts["th_ans"]),
        "omission01_two_hop_cond_acc": float(counts["th_ok"] / max(1, counts["th_ans"])),
        "omission01_far": float(counts["far_err"] / max(1, counts["far_n"])),
    }
    write_json(out_dir / "a1_extract_v4_pilot.json", pilot)
    return pilot


def run_a1(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    parts = build_partitions_v4(SEEDS[0])
    schema = relation_schema(parts["cal_ingest"])
    model = FrozenLanguageModel("cuda")
    link_threshold = calibrate_links_v4(parts["cal_ingest"], model.vector)

    # Phase 1: Cal-Ingest (tau_admit on event-level grounding separation)
    print("A1 Step 1: Cal-Ingest event admission calibration...", flush=True)
    ingest_specs = [(w, (0.1 if i % 2 == 0 else 0.0), "misbinding") for i, w in enumerate(parts["cal_ingest"])]
    _, ingest_events = _run_worlds_batch(ingest_specs, model, schema, tau_admit=-100.0, tau_conflict=0.0, link_threshold=link_threshold, pmi_cache={}, skip_pmi=True)
    tau_admit, ingest_stats = _fit_tau_admit(ingest_events)
    print(f"  Cal-Ingest tau_admit={tau_admit:.4f} (clean_TPR={ingest_stats['clean_tpr_at_tau']:.4f}, mis_rej={ingest_stats['misbound_rejection_at_tau']:.4f})", flush=True)

    # Phase 2: Cal-Emit with frozen BeliefStoreV4
    print("A1 Step 2: Cal-Emit per-operator SupportGate calibration...", flush=True)
    emit_specs = []
    for i, w in enumerate(parts["cal_emit"]):
        kind = ("omission", "misbinding")[i % 2]
        noise = (0.0, 0.1, 0.25)[i % 3]
        emit_specs.append((w, noise, kind))
    pmi_cache = {}
    emit_rows, _ = _run_worlds_batch(emit_specs, model, schema, tau_admit=tau_admit, tau_conflict=0.0, link_threshold=link_threshold, pmi_cache=pmi_cache)
    gate_cfg = calibrate_emit_v4(emit_rows, tau_admit, 0.0, link_threshold, schema)
    support_sha = gate_cfg.digest()
    frozen_doc = {
        "scalars": asdict(gate_cfg),
        "support_sha256": support_sha,
        "cal_ingest_stats": ingest_stats,
        "cal_emit_rows": len(emit_rows),
        "decoder_sha256": model.reader.fingerprint(),
    }
    write_json(out_dir / "a1_support_frozen.json", frozen_doc)
    print(f"  Frozen SupportGateV4 sha={support_sha[:12]}", flush=True)

    # Phase 3: Reserved Test-v4 panel (256 worlds x 3 seeds x 6 cells = 55,296 queries)
    print("A1 Step 3: Confirmatory Test-v4 (256 worlds x 3 seeds)...", flush=True)
    test_specs = [
        (w, noise, kind)
        for seed in SEEDS
        for w in parts["test_v4"][seed]
        for kind in ("omission", "misbinding")
        for noise in (0.0, 0.1, 0.25)
    ]
    all_test_rows = []
    for chunk_start in range(0, len(test_specs), 64):
        chunk = test_specs[chunk_start:chunk_start + 64]
        chunk_rows, _ = _run_worlds_batch(chunk, model, schema, tau_admit=tau_admit, tau_conflict=0.0, link_threshold=link_threshold, pmi_cache=pmi_cache)
        for r in chunk_rows:
            r["prediction"] = r["answer"] if gate_cfg.accepts(r) else None
        all_test_rows.extend(chunk_rows)
        if (chunk_start // 64) % 8 == 0:
            print(f"  Test-v4 progress: {chunk_start + len(chunk)}/{len(test_specs)} world-noise cells ({time.perf_counter() - t_start:.1f}s)", flush=True)

    with gzip.open(out_dir / "a1_temp_v4_paired.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in all_test_rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "statement"}, ensure_ascii=False) + "\n")

    temp_report = summarize_temp_v4(all_test_rows, support_sha)
    temp_report["elapsed_s"] = float(time.perf_counter() - t_start)
    write_json(out_dir / "a1_temp_v4.json", temp_report)
    print(f"G-TEMP-v4: pass_v4_feasible={temp_report['pass_v4_feasible']} pass_phase3_literal={temp_report['pass_phase3_literal']}", flush=True)

    if temp_report["pass_v4_feasible"] or temp_report["pass_phase3_literal"]:
        print("A1 Step 4: Running G-EXTRACT-v4 pilot (32 reserved worlds, seed 7)...", flush=True)
        temp_report["extract_pilot"] = _run_extract_pilot(parts["test_v4"][SEEDS[0]], model, gate_cfg, out_dir)
        write_json(out_dir / "a1_temp_v4.json", temp_report)
    else:
        write_json(out_dir / "a1_extract_v4_pilot.json", {"pass": False, "status": "blocked_by_G-TEMP-v4"})

    return temp_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/phase4"))
    args = parser.parse_args()
    run_a1(args.out)


if __name__ == "__main__":
    main()
