"""Chronological entity index built only from extracted mentions and alias claims."""

from collections import defaultdict
from functools import lru_cache

import numpy as np


def words(text):
    return tuple("".join(c if c.isalnum() else " " for c in text.casefold()).split())


def lexical_score(key, other):
    initials = "".join(w[0] for w in other)
    if len(initials) > 1 and "".join(key) == initials:
        return 1.0
    return len(set(key) & set(other)) / max(1, len(set(key) | set(other)))


def calibrate_links(worlds, vector, alpha=0.05):
    """Set the link cutoff on disjoint known names, acronyms and same-world competitors."""
    worlds = list(worlds)
    if len({w["world"] for w in worlds}) != 128 or any(
        w["split"] != "cal" for w in worlds
    ):
        raise ValueError("Link calibration requires the 128 Cal worlds")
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
                score = (
                    (score + float(np.dot(query, vector(description)))) / 2
                    if score
                    else 0.0
                )
                (positive if name == known else negative).append(score)
    if not positive or not negative:
        raise ValueError("Insufficient labeled link calibration pairs")
    return float(
        np.clip(
            max(np.quantile(positive, alpha), np.quantile(negative, 1 - alpha)), 0, 1
        )
    )


class EntityLinker:
    def __init__(self, vector, threshold):
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid link threshold")
        self.vector = lru_cache(maxsize=2048)(vector)
        self.threshold = threshold
        self.descriptions = defaultdict(list)
        self.names = defaultdict(list)

    def remember(self, name, context, observed):
        self.descriptions[name].append((observed, context))
        self.names[words(name)].append((observed, name))

    def alias(self, name, canonical, observed):
        self.names[words(name)].append((observed, canonical))

    def mentions(self, text, observed):
        sentence = words(text)
        return {
            name
            for key, entries in self.names.items()
            if key
            and any(sentence[i : i + len(key)] == key for i in range(len(sentence)))
            for tick, name in entries
            if tick <= observed
        }

    def resolve(self, mention, context, observed):
        key = words(mention)
        exact = [entry for entry in self.names.get(key, ()) if entry[0] <= observed]
        if exact:
            newest = max(tick for tick, _ in exact)
            choices = {name for tick, name in exact if tick == newest}
            return choices.pop() if len(choices) == 1 else mention
        ranks = []
        for name, descriptions in self.descriptions.items():
            available = [s for t, s in descriptions if t <= observed]
            if not available:
                continue
            other = words(name)
            lexical = lexical_score(key, other)
            if lexical:
                query = self.vector(context)
                dense = max(
                    float(np.dot(query, self.vector(s))) for s in available[-3:]
                )
                ranks.append(((lexical + dense) / 2, name))
        ranks.sort(reverse=True)
        if (
            ranks
            and ranks[0][0] >= self.threshold
            and (len(ranks) == 1 or ranks[0][0] > ranks[1][0])
        ):
            return ranks[0][1]
        return mention
