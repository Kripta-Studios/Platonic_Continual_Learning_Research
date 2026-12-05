"""Post-E1 comparison on truth-preserving and value-swapped candidate records."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

from .e1 import (
    BOOTSTRAP_SEED, MODELS, RESAMPLES, draw, identifiers, lexical_scores, measure, streams,
    token_audit, write_json, write_jsonl,
)
from .models import Encoder, RELEASES, checkpoint

SEEDS = (211, 223, 227, 229, 233)
N = 128
GENERATOR = "binding-swap-v1"
TEMPLATES = {
    "category": ("The status color of {s} is {v}", "{s} carries a {v} status indicator"),
    "integer": ("Device {s} registered exactly {v} events", "The event count for {s} was {v}"),
    "opaque_code": ("Device {s} has the inventory code {v}", "The code in the inventory for {s} is {v}"),
    "effective_date": ("The permit for {s} takes effect on April {v}", "April {v} is the first day the permit for {s} applies"),
}
ORDERS = ("same", "reversed")


def render(template, subjects, values, start):
    order = (start, 1 - start)
    return ". ".join(template.format(s=subjects[i], v=values[i]) for i in order) + "."


def word_counts(text):
    return Counter(re.findall(r"\b\w+\b", text.lower()))


def generate():
    rows, entities = [], []
    for seed in SEEDS:
        identity, values, surfaces, _ = streams(seed)
        for family, (reference_template, candidate_template) in TEMPLATES.items():
            family_entities = identifiers(identity, 2 * N)
            entities.extend(family_entities)
            orders = surfaces.permutation(np.tile([(0, 0), (0, 1), (1, 0), (1, 1)], (N // 4, 1)))
            for i, (reference_first, candidate_first) in enumerate(orders):
                reference_first, candidate_first = int(reference_first), int(candidate_first)
                subjects = family_entities[2 * i:2 * i + 2]
                first, second = draw(family, values), draw(family, values)
                while first == second:
                    second = draw(family, values)
                truth = (first, second)
                swapped = (second, first)
                row = {
                    "world": seed, "family": family, "pair_id": f"{seed}/{family}/{i}",
                    "subjects": subjects, "true_values": truth, "foil_values": swapped,
                    "reference_first_subject_index": reference_first,
                    "candidate_first_subject_index": candidate_first,
                    "order_stratum": "same" if reference_first == candidate_first else "reversed",
                    "reference": render(reference_template, subjects, truth, reference_first),
                    "positive": render(candidate_template, subjects, truth, candidate_first),
                    "foil": render(candidate_template, subjects, swapped, candidate_first),
                    "scores": {}, "tokens": {},
                }
                if row["positive"] == row["foil"] or word_counts(row["positive"]) != word_counts(row["foil"]):
                    raise ValueError(f"Incorrect lexical control for {row['pair_id']}")
                rows.append(row)
    if len(set(entities)) != len(entities):
        raise ValueError("Duplicate subjects among subject-pair partitions")
    lexical_scores(rows)
    if not all(row["scores"]["lexical"]["margin"] == 0 for row in rows):
        raise ValueError("Nonzero lexical margin in binding swap")
    return rows, entities


def report(rows):
    return {
        name: {
            "accuracy": float(np.mean([row["scores"][name]["score"] for row in rows])),
            "mean_margin": float(np.mean([row["scores"][name]["margin"] for row in rows])),
            "ties": sum(row["scores"][name]["margin"] == 0 for row in rows),
            "n": len(rows),
        }
        for name in (*MODELS, "lexical")
    }


def bootstrap(rows):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    world_idx = rng.integers(len(SEEDS), size=(RESAMPLES, len(SEEDS), 1))
    cells = {
        (seed, family): [row for row in rows if row["world"] == seed and row["family"] == family]
        for seed in SEEDS for family in TEMPLATES
    }
    delta = np.empty((len(SEEDS), len(TEMPLATES), N))
    for wi, seed in enumerate(SEEDS):
        for fi, family in enumerate(TEMPLATES):
            cell = cells[seed, family]
            if len(cell) != N:
                raise ValueError("Incomplete bootstrap cell")
            delta[wi, fi] = [row["scores"]["jepa"]["score"] - row["scores"]["mpnet"]["score"] for row in cell]
    samples = np.zeros(RESAMPLES)
    for fi in range(len(TEMPLATES)):
        records = rng.integers(N, size=(RESAMPLES, len(SEEDS), N))
        samples += delta[:, fi, :][world_idx, records].mean(axis=(1, 2)) / len(TEMPLATES)
    return {
        "difference_jepa_minus_mpnet": float(delta.mean()),
        "paired_95_percentile_interval": list(map(float, np.percentile(samples, (2.5, 97.5)))),
        "differences_by_world": dict(zip(map(str, SEEDS), delta.mean(axis=(1, 2)).tolist())),
    }


def summarize(rows):
    return {
        "aggregate": report(rows),
        "by_family": {family: report([row for row in rows if row["family"] == family]) for family in TEMPLATES},
        "by_order_stratum": {order: report([row for row in rows if row["order_stratum"] == order]) for order in ORDERS},
        "by_world": {str(seed): report([row for row in rows if row["world"] == seed]) for seed in SEEDS},
        **bootstrap(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/binding_swap"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    artifact_names = ("manifest.json", "summary.json", "paired.jsonl.gz")
    if any((args.out / artifact).exists() for artifact in artifact_names):
        parser.error("Output already contains study artifacts; use a new directory")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    rows, entities = generate()
    texts = [row[key] for row in rows for key in ("reference", "positive", "foil")]
    manifest = {
        "status": "in_progress", "command": ["python", "-m", "pcl.binding_swap", *sys.argv[1:]],
        "generator": GENERATOR, "post_hoc": True,
        "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ("binding_swap.py", "e1.py", "models.py")},
        "protocol_sha256": hashlib.sha256(Path("docs/BINDING_SWAP.md").read_bytes()).hexdigest(),
        "world_seeds": SEEDS, "subject_pairs_per_family_per_world": N, "templates": TEMPLATES,
        "order_design": "32 rows per reference/candidate clause-order combination within family and world",
        "lexical_baseline": "Jaccard over unique lowercased regex word tokens; candidates also match in word counts",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": RESAMPLES,
                      "units": "worlds, then paired records within each sampled world and family"},
        "token_policy": {"truncation": False, "shared_limit": 64},
        "batch_size": args.batch_size, "device": "cpu", "torch_threads": args.threads,
        "precision": "float32",
        "versions": {"python": sys.version.split()[0], **{
            pkg: version(pkg) for pkg in ("torch", "transformers", "numpy", "huggingface_hub")
        }},
        "models": {},
    }
    for name in MODELS:
        path = checkpoint(name)
        parts = path.parts
        if "snapshots" not in parts:
            raise ValueError("Binding swap requires a pinned local snapshot path containing a revision")
        manifest["models"][name] = {
            "repo": RELEASES[name][0], "subfolder": RELEASES[name][1],
            "revision": parts[parts.index("snapshots") + 1],
            "pooling": "last-layer CLS" if name == "jepa" else "last-layer attention-mask mean",
            "scoring": "L2-normalized cosine", "frozen": True,
        }
    write_json(args.out / "manifest.json", manifest)
    start = time.perf_counter()
    for name in MODELS:
        encoder = Encoder(name, "cpu")
        manifest["models"][name]["token_audit"] = token_audit(encoder, rows, [], entities, texts)
        write_json(args.out / "manifest.json", manifest)
        print(f"Encoding {len(texts)} records with {name} on CPU", flush=True)
        vectors = encoder.encode(texts, batch_size=args.batch_size)
        if not torch.isfinite(vectors).all() or torch.any(vectors.norm(dim=1) == 0):
            raise ValueError(f"{name} produced non-finite or zero embeddings")
        vectors = torch.nn.functional.normalize(vectors, dim=1).reshape(len(rows), 3, -1)
        for row, (ref, pos, foil) in zip(rows, vectors):
            row["scores"][name] = measure(float(torch.dot(ref, pos)), float(torch.dot(ref, foil)))
        del encoder
        print(f"Finished {name} after {time.perf_counter() - start:.1f} seconds", flush=True)
    write_jsonl(args.out / "paired.jsonl.gz", rows)
    write_json(args.out / "summary.json", summarize(rows))
    manifest["status"] = "complete"
    manifest["elapsed_seconds"] = time.perf_counter() - start
    manifest["files_sha256"] = {
        name: hashlib.sha256((args.out / name).read_bytes()).hexdigest() for name in artifact_names[1:]
    }
    write_json(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
