"""Append-only bi-temporal text control. Confidence revisions retain source history."""

import math
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Claim:
    id: str
    subject: str
    relation: str
    value: str | None
    valid: int
    observed: int
    text: str
    confidence: float = 0.99
    depends: tuple = ()
    grounding: float = 0.0  # log likelihood ratio from the source turn
    evidence_span: str | None = None
    extraction_logprob: float | None = None


@dataclass(frozen=True)
class TurnGap:
    observed: int
    valid: int
    entities: frozenset
    text: str


class BeliefStore:
    def __init__(self, cumulative=(), *, tau_overwrite=0.0, detect_conflicts=False):
        self.claims = {}
        self.groups = defaultdict(list)
        self.revisions = defaultdict(list)
        self.children = defaultdict(set)
        self.cumulative = set(cumulative)
        if not math.isfinite(tau_overwrite):
            raise ValueError("Invalid overwrite threshold")
        self.tau_overwrite = tau_overwrite
        self.detect_conflicts = detect_conflicts
        self.gaps = []

    def mark_gap(self, observed, valid, entities, text):
        self.gaps.append(TurnGap(observed, valid, frozenset(entities), text))

    def add(self, claim):
        if claim.id in self.claims:
            if self.claims[claim.id] == claim:
                return
            raise ValueError("Conflicting event ID")
        if not 0 < claim.confidence < 1 or not math.isfinite(claim.grounding):
            raise ValueError("Confidence must lie in (0, 1)")
        if claim.evidence_span is not None and (
            not claim.evidence_span or claim.evidence_span not in claim.text
        ):
            raise ValueError("Invalid source evidence span")
        if claim.extraction_logprob is not None and (
            not math.isfinite(claim.extraction_logprob) or claim.extraction_logprob > 0
        ):
            raise ValueError("Invalid extraction log probability")
        if any(
            p not in self.claims or self.claims[p].observed > claim.observed
            for p in claim.depends
        ):
            raise ValueError("Missing or future dependency")
        self.claims[claim.id] = claim
        self.groups[claim.subject, claim.relation].append(claim)
        for parent in claim.depends:
            self.children[parent].add(claim.id)

    def revise(self, id, observed, log_odds_delta):
        if observed < self.claims[id].observed or not math.isfinite(log_odds_delta):
            raise ValueError("Invalid revision")
        queue, seen = deque([id]), set()
        while queue:
            current = queue.popleft()
            if current not in seen:
                seen.add(current)
                self.revisions[current].append((observed, log_odds_delta))
                queue.extend(self.children[current])

    def versions(self, subject, relation, valid, observed):
        resolved, visiting = {}, set()

        def resolve(group):
            if group in resolved:
                return resolved[group]
            if group in visiting:
                return {}
            visiting.add(group)
            candidates = sorted(
                (
                    c
                    for c in self.groups.get(group, ())
                    if c.valid <= valid and c.observed <= observed
                ),
                key=lambda c: (c.valid, c.observed, c.id),
                reverse=True,
            )
            records, active = {}, False
            for c in candidates:
                score = math.log(c.confidence / (1 - c.confidence)) + c.grounding
                score += sum(d for t, d in self.revisions[c.id] if t <= observed)
                supported = True
                for id in c.depends:
                    parent = self.claims[id]
                    source = resolve((parent.subject, parent.relation)).get(id)
                    if source is None or source[1] != "ACTIVE":
                        supported = False
                        break
                gap = any(
                    c.subject in g.entities
                    and c.observed < g.observed <= observed
                    and c.valid <= g.valid <= valid
                    for g in self.gaps
                )
                if score <= self.tau_overwrite or not supported or gap:
                    status = "NEEDS_RECHECK"
                elif active:
                    status = "SUPERSEDED"
                else:
                    status = "ACTIVE" if c.value is not None else "RETRACTED"
                    active = group[1] not in self.cumulative or c.value is None
                records[c.id] = (c, status, score)
            if self.detect_conflicts and group[1] not in self.cumulative:
                # Equally effective, differently sourced assertions compete. A later
                # effective date remains a legitimate replacement.
                winner = next(
                    (r for r in records.values() if r[1] in {"ACTIVE", "RETRACTED"}),
                    None,
                )
                if winner:
                    same = [
                        r
                        for r in records.values()
                        if r[0].valid == winner[0].valid and r[1] != "NEEDS_RECHECK"
                    ]
                    strongest = max(same, key=lambda r: r[2])
                    competing = [r for r in same if r[0].value != strongest[0].value]
                    conflict = any(
                        strongest[2] - r[2] <= max(0, self.tau_overwrite)
                        for r in competing
                    )
                    for claim, _, strength in same:
                        status = "SUPERSEDED"
                        if conflict:
                            status = "CONFLICT"
                        elif claim.id == strongest[0].id:
                            status = (
                                "ACTIVE" if claim.value is not None else "RETRACTED"
                            )
                        records[claim.id] = (claim, status, strength)
            visiting.remove(group)
            resolved[group] = records
            return records

        yield from resolve((subject, relation)).values()

    def values(self, subject, relation, valid, observed):
        return [
            c.value
            for c, status, _ in self.versions(subject, relation, valid, observed)
            if status == "ACTIVE"
        ]

    def answer(self, operator, subject, relation, valid, observed, argument=None):
        values = self.values(subject, relation, valid, observed)
        if operator == "lookup":
            return next(iter(values), None)
        if operator == "follow":
            return (
                self.answer("lookup", values[0], argument, valid, observed)
                if values
                else None
            )
        if operator == "count":
            return len(values)
        if operator == "compare":
            other = self.values(argument, relation, valid, observed)
            return (
                subject
                if len(values) > len(other)
                else argument
                if len(other) > len(values)
                else "tie"
            )
        raise ValueError(operator)


def reciprocal_rank_fusion(lexical, dense, entity, k=60):
    scores = defaultdict(float)
    for ranking in (lexical, dense, entity):
        for pos, id in enumerate(dict.fromkeys(ranking), 1):
            scores[id] += 1 / (k + pos)
    return sorted(scores, key=lambda id: (-scores[id], id))


class AdaptiveSupport:
    def __init__(self, calibration, alpha=0.05, step=0.01, *, negative_margins=()):
        self.margins = deque(calibration, maxlen=512)
        self.negative_margins = deque(negative_margins, maxlen=512)
        if not self.margins or not 0 < alpha < 1:
            raise ValueError("Missing calibration or invalid target error")
        self.target = self.alpha = alpha
        self.step = step

    @staticmethod
    def margin(top, runner_up, size, *, retract_risk=0.0, d_eff=768):
        if (
            not all(0 <= s <= 1 for s in (top, runner_up, retract_risk))
            or size < 0
            or d_eff <= 0
        ):
            raise ValueError("Invalid support probabilities, count or dimension")
        return (
            top
            - max(runner_up, retract_risk)
            - math.sqrt(2 * math.log(max(2, size)) / d_eff)
        )

    def accepts(
        self,
        margin,
        answer_logprob,
        prior_logprob,
        unknown_logprob=-math.inf,
        tau_pmi=0.0,
    ):
        delta = answer_logprob - max(prior_logprob, unknown_logprob)
        return margin >= self.threshold() and delta >= tau_pmi

    def threshold(self):
        floor = np.quantile(self.margins, self.target)
        if self.negative_margins:
            floor = max(floor, np.quantile(self.negative_margins, 1 - self.alpha))
        return float(floor)

    def observe(self, supported_margin, missed, *, negative=False):
        (self.negative_margins if negative else self.margins).append(supported_margin)
        self.alpha = float(
            np.clip(self.alpha + self.step * (self.target - missed), 0.005, 0.25)
        )
