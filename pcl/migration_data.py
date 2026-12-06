"""Compositional English paraphrases for a reproducible 10k offline index."""

import random
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from .stream import tokens

SUBJECTS = (
    "doctor|physician",
    "chef|cook",
    "sailor|mariner",
    "student|pupil",
    "lawyer|attorney",
    "teacher|instructor",
    "guard|watchman",
    "driver|motorist",
    "artist|painter",
    "journalist|reporter",
    "merchant|trader",
    "farmer|grower",
)
ACTIONS = (
    "bought|purchased",
    "hid|concealed",
    "found|discovered",
    "fixed|repaired",
    "examined|inspected",
    "carried|transported",
    "made|crafted",
    "ruined|destroyed",
    "cleaned|washed",
    "obtained|acquired",
    "displayed|exhibited",
    "chose|selected",
)
OBJECTS = (
    "bike|bicycle",
    "couch|sofa",
    "car|automobile",
    "coat|jacket",
    "picture|photograph",
    "rug|carpet",
    "cup|mug",
    "boat|vessel",
    "parcel|package",
    "letter|missive",
    "bag|sack",
    "book|volume",
)
PLACES = (
    "shop|store",
    "port|harbor",
    "woods|forest",
    "school|academy",
    "office|workplace",
    "factory|plant",
    "garden|yard",
    "beach|seashore",
    "village|hamlet",
    "hotel|inn",
    "church|chapel",
    "cave|cavern",
)


def pairs():
    combinations = list(product(SUBJECTS, ACTIONS, OBJECTS, PLACES))
    random.Random(7051).shuffle(combinations)
    rows = []
    for combination in combinations[:11024]:
        (s, a, o, p), (t, b, v, w) = zip(*(word.split("|") for word in combination))
        rows.append((f"The {s} {a} the {o} at the {p}.", f"At a {w}, a {t} {b} a {v}."))
    return rows


def lexical_hits(documents, queries, ids, k=10):
    docs = [tokens(doc) for doc in documents]
    sizes = np.array([len(d) for d in docs])
    postings = defaultdict(list)
    for i, doc in enumerate(docs):
        for term, tf in Counter(doc).items():
            postings[term].append((i, tf))
    weights = {}
    for term, posting in postings.items():
        idx, tf = np.asarray(posting).T
        idf = np.log1p((len(docs) - len(idx) + 0.5) / (len(idx) + 0.5))
        weights[term] = (
            idx,
            idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * sizes[idx] / sizes.mean())),
        )
    hits = []
    for query, target in zip(queries, ids, strict=True):
        scores = np.zeros(len(docs))
        for term in set(tokens(query)) & weights.keys():
            idx, weight = weights[term]
            scores[idx] += weight
        hits.append(target in np.argsort(-scores, kind="stable")[:k])
    return np.array(hits)
