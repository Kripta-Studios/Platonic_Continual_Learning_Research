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


class BeliefStore:
    def __init__(self, cumulative=()):
        self.claims = {}
        self.groups = defaultdict(list)
        self.revisions = defaultdict(list)
        self.children = defaultdict(set)
        self.cumulative = set(cumulative)

    def add(self, claim):
        if claim.id in self.claims:
            if self.claims[claim.id] == claim:
                return
            raise ValueError("Conflicting event ID")
        if not 0 < claim.confidence < 1:
            raise ValueError("Confidence must lie in (0, 1)")
        if any(
            p not in self.claims or self.claims[p].observed > claim.observed for p in claim.depends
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
                score = math.log(c.confidence / (1 - c.confidence))
                score += sum(d for t, d in self.revisions[c.id] if t <= observed)
                supported = True
                for id in c.depends:
                    parent = self.claims[id]
                    source = resolve((parent.subject, parent.relation)).get(id)
                    if source is None or source[1] != "ACTIVE":
                        supported = False
                        break
                if score <= 0 or not supported:
                    status = "NEEDS_RECHECK"
                elif active:
                    status = "SUPERSEDED"
                else:
                    status = "ACTIVE" if c.value is not None else "RETRACTED"
                    active = group[1] not in self.cumulative or c.value is None
                records[c.id] = (c, status, score)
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
            return self.answer("lookup", values[0], argument, valid, observed) if values else None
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
    def __init__(self, calibration, alpha=0.05, step=0.01):
        self.margins = deque(calibration, maxlen=512)
        if not self.margins or not 0 < alpha < 1:
            raise ValueError("Missing calibration or invalid target error")
        self.target = self.alpha = alpha
        self.step = step

    @staticmethod
    def margin(top, runner_up, size):
        return (top - runner_up) / math.sqrt(2 * math.log(max(2, size)))

    def accepts(self, margin, answer_logprob, prior_logprob):
        return margin >= np.quantile(self.margins, self.alpha) and answer_logprob > prior_logprob

    def observe(self, supported_margin, missed):
        self.margins.append(supported_margin)
        self.alpha = float(np.clip(self.alpha + self.step * (self.target - missed), 0, 1))
