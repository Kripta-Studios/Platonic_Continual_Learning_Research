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
        weights = {t: math.log1p((len(active) - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        lexical = [sum(weights[t] for t in query & bag) for bag in bags]
        dense = np.stack([self.vector(c.text) for c in active]) @ self.vector(question)
        ids = [c.id for c in active]
        order = lambda scores: [ids[i] for i in np.argsort(-np.asarray(scores), kind="stable")]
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
