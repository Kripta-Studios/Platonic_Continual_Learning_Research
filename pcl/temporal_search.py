"""Temporal text retrieval with exact aliases, dense similarity and lexical support."""

import math
import re
from collections import Counter

import numpy as np

from .belief_store import reciprocal_rank_fusion
from .stream import tokens


class TemporalSearch:
    def __init__(self, store, aliases, vector):
        self.store = store
        self.aliases = aliases
        self.vector = vector

    def rank(self, question, subject, relation, valid, observed):
        # Resolve status over complete version groups before retrieving candidates.
        subject = self.aliases.get(subject, subject)
        active = []
        entity = []
        for s, r in self.store.groups:
            for claim, status, score in self.store.versions(s, r, valid, observed):
                if status == "ACTIVE":
                    active.append(claim)
                    if (s, r) == (subject, relation):
                        entity.append(claim.id)
        if not entity:
            return []
        query = set(tokens(question))
        bags = [set(tokens(c.text)) for c in active]
        df = Counter(term for bag in bags for term in query & bag)
        weights = {
            t: math.log1p((len(active) - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }
        lexical = [sum(weights[t] for t in query & bag) for bag in bags]
        dense = np.stack([self.vector(c.text) for c in active]) @ self.vector(question)
        ids = [c.id for c in active]
        order = lambda scores: [
            ids[i] for i in np.argsort(-np.asarray(scores), kind="stable")
        ]
        fused = reciprocal_rank_fusion(order(lexical), order(dense), entity)
        allowed = set(entity)
        return [self.store.claims[i] for i in fused if i in allowed]

    def ask(self, text, valid, observed):
        patterns = (
            (r"Who leads (.+)\?", "lookup", "lead"),
            (r"Where is the team leading (.+) based\?", "follow", "lead"),
            (r"How many visits has (.+) completed\?", "count", "visit"),
            (r"Who completed more visits, (.+) or (.+)\?", "compare", "visit"),
        )
        for pattern, op, relation in patterns:
            m = re.fullmatch(pattern, text)
            if not m:
                continue
            first = self.rank(text, m[1], relation, valid, observed)
            if op == "count":
                return len(first)
            if op == "compare":
                second = self.rank(text, m[2], relation, valid, observed)
                return (
                    self.aliases.get(m[1], m[1])
                    if len(first) > len(second)
                    else self.aliases.get(m[2], m[2])
                    if len(second) > len(first)
                    else "tie"
                )
            if op == "follow" and first:
                first = self.rank(text, first[0].value, "place", valid, observed)
            return first[0].value if first else None
        return None


class NaturalTemporalSearch:
    """Natural-language query planning over a chronological, non-latent store."""

    def __init__(self, store, linker, model, symmetric=()):
        self.store, self.linker, self.model = store, linker, model
        self.symmetric = frozenset(symmetric)

    def rank(self, question, subject, relation, valid, observed):
        subject = self.linker.resolve(subject, question, observed)
        active, edges = [], {}
        for s, r in self.store.groups:
            for claim, status, logodds in self.store.versions(s, r, valid, observed):
                if status != "ACTIVE":
                    continue
                active.append(claim)
                if r == relation:
                    if s == subject:
                        edges[claim.id] = (claim.value, logodds)
                    elif r in self.symmetric and claim.value == subject:
                        edges[claim.id] = (s, logodds)
        if not edges:
            return []
        query = set(tokens(question))
        bags = [Counter(tokens(c.text)) for c in active]
        avg_length = sum(sum(bag.values()) for bag in bags) / len(bags) or 1
        df = Counter(term for bag in bags for term in query.intersection(bag))
        lexical = []
        for bag in bags:
            length = sum(bag.values()) / avg_length
            lexical.append(
                sum(
                    math.log1p((len(bags) - df[t] + 0.5) / (df[t] + 0.5))
                    * bag[t]
                    * 2.2
                    / (bag[t] + 1.2 * (0.25 + 0.75 * length))
                    for t in query.intersection(bag)
                )
            )
        qvec = self.linker.vector(question)
        dense = [np.dot(self.linker.vector(c.text), qvec) for c in active]

        def ranking(scores):
            return [
                active[i].id for i in np.argsort(-np.asarray(scores), kind="stable")
            ]

        fused = reciprocal_rank_fusion(ranking(lexical), ranking(dense), list(edges))
        return [(cid, *edges[cid]) for cid in fused if cid in edges]

    def ask(self, question, valid, observed):
        inventory = {
            c.relation for c in self.store.claims.values() if c.observed <= observed
        }
        try:
            plan = self.model.plan(question, inventory)
            return self.execute(plan, question, valid, observed)
        except (ValueError, KeyError, TypeError, AttributeError):
            return None

    def paths(self, first, question, next_relation, valid, observed):
        paths = {}
        for _, entity, first_score in first[:3]:
            second = self.rank(question, entity, next_relation, valid, observed)
            for _, value, second_score in second[:3]:
                probability = math.exp(
                    -np.logaddexp(0, -first_score) - np.logaddexp(0, -second_score)
                )
                paths[value] = max(probability, paths.get(value, 0))
        return sorted(paths.items(), key=lambda entry: entry[1], reverse=True)

    def execute(self, plan, question, valid, observed):
        op = plan["operator"]
        when = plan.get("valid")
        if when is not None:
            if type(when) is not int or when > valid:
                return None
            valid = when
        first = self.rank(question, plan["subject"], plan["relation"], valid, observed)
        if op == "count":
            return len(first)
        if op == "compare":
            other = self.rank(
                question, plan["argument"], plan["relation"], valid, observed
            )
            winner = plan["subject"] if len(first) > len(other) else plan["argument"]
            return (
                self.linker.resolve(winner, question, observed)
                if len(first) != len(other)
                else "tie"
            )
        if op == "multi_hop":
            ranked = self.paths(first, question, plan["argument"], valid, observed)
            if not ranked or ranked[0][1] <= 0.5:
                return None
            if len(ranked) > 1 and math.isclose(ranked[0][1], ranked[1][1]):
                return None
            return ranked[0][0]
        if op in {"lookup", "temporal_as_of", "abstain_check"}:
            return first[0][1] if first else None
        raise ValueError(f"Unknown operator {op}")
