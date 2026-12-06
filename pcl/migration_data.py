"""Compositional English paraphrases for a reproducible 10k offline index."""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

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


# Frozen offline corpus contract for confirmatory migration.
PHASE3_CORPORA = ("paws", "factual")
PAWS = "datasets--google-research-datasets--paws/snapshots/161ece9501cf0a11f3e48bd356eaa82de46d6a09/labeled_final/test-00000-of-00001.parquet"
QQP = "datasets--nyu-mll--glue/snapshots/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qqp/validation-00000-of-00001.parquet"
DOLLY = "datasets--databricks--databricks-dolly-15k/snapshots/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl"


def sentence_key(text):
    return hashlib.sha256(text.strip().casefold().encode("utf-8")).hexdigest()


def query_ids():
    rng = torch.Generator().manual_seed(7)
    return torch.cat((torch.randperm(9744, generator=rng)[:512], torch.arange(9744, 10000)))


def paws_components(rows):
    """Keep actual positive edges as paraphrases, split by transitive component."""
    parent = {}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    positives, negatives = [], {}
    for row in rows:
        a, b = row["sentence1"], row["sentence2"]
        x, y = sentence_key(a), sentence_key(b)
        if row["label"] == 1:
            parent.setdefault(x, x)
            parent.setdefault(y, y)
            parent[root(x)] = root(y)
            positives.append((x, a, b))
        elif row["label"] == 0:
            negatives.update({x: a, y: b})
        else:
            raise ValueError("Unexpected PAWS label")
    components = {}
    for x, a, b in positives:
        components.setdefault(root(x), (a, b))
    return list(components.values()), {k: v for k, v in negatives.items() if k not in parent}


def qqp_exclusion(cache):
    import pyarrow.parquet as pq

    questions = pq.read_table(cache / QQP, columns=["question1", "question2"])
    texts = {text.strip() for column in questions.columns for text in column.to_pylist() if text}
    phase2_pool = sum(3 <= len(text.split()) <= 32 for text in texts)
    return {sentence_key(text) for text in texts}, phase2_pool


def supplement(cache):
    """Use bounded English factual sentences from the pinned local Dolly contexts."""
    with (cache / DOLLY).open(encoding="utf-8") as source:
        for line in source:
            context = json.loads(line)["context"]
            for sentence in re.split(r"(?<=[.!?])\s+", context):
                if 8 <= len(sentence.split()) <= 60 and len(sentence) <= 400:
                    yield sentence.strip()


def paws_corpus(cache):
    import pyarrow.parquet as pq

    rows = pq.read_table(cache / PAWS).to_pylist()
    components, negatives = paws_components(rows)
    random.Random(7051).shuffle(components)
    qqp, phase2_pool = qqp_exclusion(cache)
    paws = {sentence_key(row[field]) for row in rows for field in ("sentence1", "sentence2")}
    overlap = len(paws & qqp)
    used = paws | qqp
    documents = list(negatives.values())
    target_count = 10000 - 768
    for sentence in supplement(cache):
        key = sentence_key(sentence)
        if key not in used:
            documents.append(sentence)
            used.add(key)
            if len(documents) == target_count:
                break
    if len(components) < 1792 or len(documents) != target_count:
        raise ValueError("Insufficient independent local PAWS clusters or distractors")
    ids = query_ids().tolist()
    bank = dict(zip(ids, components[1024:1792], strict=True))
    filler = iter(documents)
    pairs = components[:1024] + [bank[i] if i in bank else (next(filler), "") for i in range(10000)]
    summary = {
        "pairs": len(rows),
        "positive_pairs": sum(r["label"] == 1 for r in rows),
        "negative_pairs": sum(r["label"] == 0 for r in rows),
        "positive_clusters": len(components),
        "negative_only_sentences": len(negatives),
        "calibration_clusters": 1024,
        "pre_change_clusters": 512,
        "post_change_clusters": 256,
        "reserve_clusters": len(components) - 1792,
        "documents": 10000,
        "qqp_unique_normalized": len(qqp),
        "qqp_phase2_qualified": phase2_pool,
        "qqp_file_sha256": hashlib.sha256((cache / QQP).read_bytes()).hexdigest(),
        "qqp_overlap": overlap,
        "paws_file_sha256": hashlib.sha256((cache / PAWS).read_bytes()).hexdigest(),
        "bank_sha256": hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode()).hexdigest(),
        "passed": len(components) >= 1792 and overlap == 0,
    }
    return pairs, summary


def paws_audit():
    from huggingface_hub.constants import HF_HUB_CACHE

    return paws_corpus(Path(HF_HUB_CACHE))[1]


# Equivalent terminology across registers in descriptions of staffed workshops.
WORKPLACES = (
    "observatory|astronomical station",
    "foundry|casting works",
    "harbor|seaport",
    "quarry|stone pit",
    "forge|smithy",
    "railway|railroad",
    "mill|grinding plant",
    "studio|atelier",
    "hangar|aircraft shed",
    "laboratory|research facility",
    "shipyard|dockyard",
    "bakery|bakehouse",
)
ARTICLES = (
    "casing|outer shell",
    "beam|girder",
    "panel|plate",
    "handle|grip",
    "lining|inner layer",
    "column|pillar",
    "support|brace",
    "cover|lid",
)
MATERIALS = (
    "steel|alloyed iron",
    "copper|cuprum",
    "glass|vitreous material",
    "oak|oakwood",
    "wool|sheep fleece",
    "rubber|elastic gum",
    "bronze|copper tin alloy",
    "silver|argentum",
    "leather|tanned hide",
    "paper|cellulose sheet",
    "clay|earthen material",
    "cotton|cotton fibre",
    "nylon|polyamide",
    "tin|stannum",
    "gold|aurum",
    "marble|crystalline limestone",
)
ROLES = (
    "carpenter|woodworker",
    "surveyor|land measurer",
    "welder|metal joiner",
    "painter|decorator",
    "plumber|pipe fitter",
    "driver|motorist",
    "chemist|chemical scientist",
    "farmer|grower",
    "teacher|instructor",
    "sailor|mariner",
    "doctor|physician",
    "chef|cook",
    "guard|watchman",
    "merchant|trader",
    "lawyer|attorney",
    "porter|baggage carrier",
    "pilot|aviator",
    "writer|author",
    "journalist|reporter",
    "smith|metalworker",
    "tailor|clothing maker",
    "baker|bread maker",
    "mason|stoneworker",
    "artist|painter",
)


def factual_rows():
    facts = list(product(WORKPLACES, ARTICLES, MATERIALS, ROLES))
    random.Random(7051).shuffle(facts)
    records = []
    for i, record in enumerate(facts[:11024]):
        (site, obj, mat, role), (where, item, substance, worker) = zip(
            *(v.split("|") for v in record)
        )
        doc = f"At the {site}, a {role} installed a {mat} {obj}."
        query = (
            f"A {worker} fitted a {item} made of {substance} in the {where}.",
            f"The {item} at the {where} was fitted by a {worker} using {substance}.",
            f"Installation by the {worker} at the {where} used {substance} for the {item}.",
            f"The {item} which the {worker} set up at the {where} consists of {substance}.",
        )[i % 4]
        records.append((doc, query))
    return records


def corpus_rows(corpus):
    from huggingface_hub.constants import HF_HUB_CACHE

    if corpus not in PHASE3_CORPORA:
        raise ValueError(f"Unregistered Phase 3 corpus {corpus!r}")
    cache = Path(HF_HUB_CACHE)
    if corpus == "paws":
        rows, audit = paws_corpus(cache)
        if not audit["passed"]:
            raise ValueError("PAWS partition failed its audit")
        return rows
    rows = factual_rows()
    if {sentence_key(s) for row in rows for s in row} & qqp_exclusion(cache)[0]:
        raise ValueError("Factual corpus overlaps QQP validation")
    return rows
