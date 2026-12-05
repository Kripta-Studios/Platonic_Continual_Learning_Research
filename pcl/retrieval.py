"""Temporally filtered BM25 or checkpoint retrieval on the saved stream panels."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import time

import numpy as np

from .stream import Event, Question, Retriever, Store, read_rows, solve, tokens, write_rows


def corpus_text(event):
    return f"{event.subject} {event.relation} {event.value}"


class BM25:
    """IDF and mean length use only records available at this query's time."""
    def __init__(self, index):
        self.index = index
        docs = [tokens(corpus_text(e)) for e in index.events]
        self.length = np.array([len(d) for d in docs])
        postings = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, freq in Counter(doc).items():
                postings[term].append((i, freq))
        self.terms = {term: np.array(pairs).T for term, pairs in postings.items()}

    def scores(self, q):
        ix = self.index
        live = (ix.observed <= q.cutoff) & (ix.start <= q.at) & (q.at < ix.end)
        n = live.sum()
        scores = np.zeros(len(live))
        if not n:
            return scores
        mean_length = self.length[live].mean()
        for term in set(tokens(q.text)):
            if term not in self.terms:
                continue
            doc, tf = self.terms[term]
            df = live[doc].sum()
            idf = math.log1p((n - df + 0.5) / (df + 0.5))
            norm = 1.2 * (0.25 + 0.75 * self.length[doc] / mean_length)
            scores[doc] += idf * tf * 2.2 / (tf + norm)
        return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", type=Path, default=Path("results/stream"))
    parser.add_argument("--method", choices=("bm25", "mpnet", "jepa"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    store = Store()
    store.commit([Event(**e) for e in read_rows(args.stream / "events.jsonl.gz")])
    questions = [Question(**q) for q in read_rows(args.stream / "questions.jsonl.gz")]
    ix = Retriever(store)
    counts = defaultdict(Counter)
    started = time.perf_counter()
    if args.method == "bm25":
        bm25 = BM25(ix)
        scores = (bm25.scores(q) for q in questions)
    else:
        from .models import Encoder
        from torch.nn.functional import normalize
        encoder = Encoder(args.method)
        keys = normalize(encoder.encode([corpus_text(e) for e in ix.events], batch_size=96))
        texts = list(dict.fromkeys(q.text for q in questions))
        values = normalize(encoder.encode(texts, batch_size=96))
        unique = dict(zip(texts, values))
        def batches():
            import torch
            torch.set_num_threads(4)
            for i in range(0, len(questions), 64):
                query = torch.stack([unique[q.text] for q in questions[i:i + 64]])
                yield from (query @ keys.T).numpy()
        scores = batches()

    def evaluate():
        for q, score in zip(questions, scores, strict=True):
            ids = ix.rank(q, score, limit=8)
            outcomes = {}
            for k in (1, 4, 8):
                selected = ids[:k]
                guess, _ = solve([ix.payload[key] for key in selected], q.subject, q.relation,
                                 two_hop=q.family == "two-hop")
                hit = bool(q.supports) and any(set(path) <= set(selected) for path in q.supports)
                cell = counts[(q.panel, q.family, k)]
                cell["questions"] += 1
                cell["exact"] += int(guess == q.answer)
                cell["with_support"] += int(bool(q.supports))
                cell["all_support"] += int(hit)
                cell["exact_with_all_support"] += int(hit and guess == q.answer)
                outcomes[k] = {"guess": guess, "all_support": hit}
            yield {"question_id": q.question_id, "ranked": ids, "outcomes": outcomes}
    write_rows(args.out / "ranked.jsonl.gz", evaluate())
    result = {"method": args.method, "seconds": time.perf_counter() - started,
              "cells": [{"panel": panel, "family": family, "k": k, **cell}
                        for (panel, family, k), cell in counts.items()]}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

