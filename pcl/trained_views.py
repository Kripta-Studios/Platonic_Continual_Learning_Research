"""Select a JEPA training view on paired validation, then test frozen QA."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import normalize

from .frozen_stream import write_rows
from .models import Encoder
from .reader import Projector, Reader, checkpoint_identity, digest, write_json
from .trained_view_data import CANDIDATES

SEED = 84409
BUDGETS = (10, 300)
FIELDS = ("color", "access code")


@dataclass(frozen=True)
class Map:
    source_mean: torch.Tensor
    target_mean: torch.Tensor
    anchor_centered: torch.Tensor
    dual: torch.Tensor

    def __call__(self, vectors):
        return (((vectors.double() - self.source_mean) @ self.anchor_centered.T)
                @ self.dual + self.target_mean).float()

    def save(self, path):
        np.savez_compressed(path, **{key: value.numpy() for key, value in vars(self).items()})


def fit(source, reference):
    source, reference = source.double(), reference.double()
    source_mean, target_mean = source.mean(0), reference.mean(0)
    centered = source - source_mean
    gram = centered @ centered.T
    penalty = 0.01 * gram.diag().mean()
    dual = torch.linalg.solve(gram + penalty * torch.eye(len(source), dtype=gram.dtype),
                              reference - target_mean)
    return Map(source_mean, target_mean, centered, dual)


def validation_splits(rows):
    rng = np.random.default_rng(SEED)
    subjects = {field: list(dict.fromkeys(r["subject"] for r in rows if r["field"] == field))
                for field in FIELDS}
    for seed_index in range(10):
        left = set()
        for field_index, field in enumerate(FIELDS):
            permuted = rng.permutation(subjects[field])
            left.update(permuted[:37 + ((seed_index + field_index) % 2)])
        yield tuple(torch.tensor([i for i, row in enumerate(rows)
                                  if (row["subject"] in left) == flag]) for flag in (True, False))


def select(view_vectors, reference, rows):
    splits = list(validation_splits(rows))
    scores = {}
    for candidate in CANDIDATES:
        vectors = view_vectors[candidate]
        folds = []
        for halves in splits:
            for train, held in (halves, halves[::-1]):
                mapped = fit(vectors[train], reference[train])(vectors[held])
                cosine = normalize(mapped) @ normalize(reference[held]).T
                hits = (cosine.argmax(dim=1) == torch.arange(len(held))).tolist()
                folds.append({"n": len(held), "exact": sum(hits),
                              "held": [rows[i]["id"] for i in held.tolist()], "hits": hits})
        scores[candidate] = {"recall_at_1": sum(fold["exact"] for fold in folds) /
                             sum(fold["n"] for fold in folds), "folds": folds}
    selected = max(CANDIDATES, key=lambda candidate: scores[candidate]["recall_at_1"])
    return {"selected": selected, "seed": SEED, "candidate_order": CANDIDATES, "results": scores}


def worlds(rows):
    result = defaultdict(list)
    for index, row in enumerate(rows):
        result[row["world"]].append(index)
    return result


def retrieve(rows, vectors, reference):
    scores = normalize(vectors) @ normalize(reference).T
    output = [None] * len(rows)
    for candidates in worlds(rows).values():
        for idx in candidates:
            row = rows[idx]
            ranked = sorted(candidates, key=lambda target: (-scores[idx, target].item(), target))
            foil, = [target for target in candidates
                     if rows[target]["subject"] == row["subject"] and target != idx]
            margin = float(scores[idx, idx] - scores[idx, foil])
            output[idx] = {"retrieved_index": ranked[0], "retrieved_id": rows[ranked[0]]["id"],
                           "rank": ranked.index(idx) + 1, "same_subject_foil_id": rows[foil]["id"],
                           "gold_cosine": float(scores[idx, idx]),
                           "foil_cosine": float(scores[idx, foil]), "foil_margin": margin,
                           "foil_credit": 1 if margin > 0 else 0.5 if margin == 0 else 0}
    return output


def both(rows, check):
    per_subject = defaultdict(list)
    for row in rows:
        per_subject[row["subject"]].append(check(row))
    assert all(len(trials) == 2 for trials in per_subject.values())
    return sum(all(trials) for trials in per_subject.values())


def summarize(rows):
    output = {}
    for field in ("all", *FIELDS):
        subset = [row for row in rows if field == "all" or row["field"] == field]
        output[field] = {
            "n": len(subset), "subjects": len(subset) // 2,
            "bank_exact": sum(row["rank"] == 1 for row in subset),
            "bank_both": both(subset, lambda row: row["rank"] == 1),
            "foil_credit": sum(row["foil_credit"] for row in subset),
            "foil_ties": sum(row["foil_margin"] == 0 for row in subset),
            "foil_both_strict": both(subset, lambda row: row["foil_credit"] == 1),
            "direct_exact": sum(row["direct"]["correct"] for row in subset),
            "direct_both": both(subset, lambda row: row["direct"]["correct"]),
            "text_exact": sum(row["text"]["correct"] for row in subset),
            "text_both": both(subset, lambda row: row["text"]["correct"]),
        }
    return output


def value(row, metric):
    if metric == "bank":
        return row["rank"] == 1
    if metric == "foil":
        return row["foil_credit"]
    return row[metric]["correct"]


def contrast(left, right):
    assert [row["id"] for row in left] == [row["id"] for row in right]
    output = {}
    for field in FIELDS:
        pairs = [(a, b) for a, b in zip(left, right, strict=True) if a["field"] == field]
        rng = np.random.default_rng(SEED + 1)
        world_draws = rng.integers(5, size=(10000, 5, 1))
        subject_draws = rng.integers(24, size=(10000, 5, 24))
        output[field] = {}
        for metric in ("bank", "foil", "direct", "text"):
            cells = np.array([float(value(a, metric)) - float(value(b, metric))
                              for a, b in pairs]).reshape(5, 24, 2).mean(axis=-1)
            samples = cells[world_draws, subject_draws].mean(axis=(1, 2))
            output[field][metric] = {"difference": float(cells.mean()),
                                     "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
                                     "by_world": cells.mean(1).tolist()}
    return output


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("runs/trained-study"))
    parser.add_argument("--data", type=Path, default=Path("runs/trained-study/data/panels.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/trained_views"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch", type=int, default=64)
    return parser.parse_args()


def main():
    args = parse()
    started = time.monotonic()
    torch.set_num_threads(4)
    rows = read(args.data)
    groups = {split: [r for r in rows if r["split"] == split] for split in ("anchor", "validation", "test")}
    assert list(map(len, groups.values())) == [300, 300, 480]
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["answer"] for r in rows if r["field"] == "access code"}) == 540
    subjects = [{r["subject"] for r in group} for group in groups.values()]
    assert len(set.union(*subjects)) == sum(map(len, subjects))
    code_pairs = defaultdict(list)
    for row in groups["test"]:
        if row["field"] == "access code":
            code_pairs[row["subject"]].append(row["answer"])
    assert all(len(pair) == 2 and sorted(pair[0]) == sorted(pair[1]) and pair[0][0] == pair[1][0]
               and sum(a != b for a, b in zip(*pair, strict=True)) == 2 for pair in code_pairs.values())
    assert ["0739", "0793"] in code_pairs.values()
    assert sum(pair[0].startswith("0") for pair in code_pairs.values()) == 30
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "facts.jsonl.gz", rows)
    vectors = {}
    training = {}
    bootstrap_identity = None
    eval_stages = ("anchor", "validation")
    model_names = ("mpnet", *CANDIDATES)
    for name in model_names:
        if name != "mpnet":
            folder = args.models / name
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            assert (manifest["seed"], manifest["steps"], manifest["batch"]) == (7, 100, 64)
            training_path = args.data.parent / f"{name}.jsonl"
            assert manifest["input_sha256"] == digest(training_path)
            bootstrap = [{k: v for k, v in row.items() if k != "view_b"} for row in read(training_path)]
            if bootstrap_identity is None:
                bootstrap_identity = bootstrap
                assert len(bootstrap) == 20000
                assert not {r["subject"] for r in bootstrap} & set.union(*subjects)
                assert not {r["value"] for r in bootstrap if r["field"] == "access code"} & {
                    r["answer"] for r in rows if r["field"] == "access code"}
            assert bootstrap == bootstrap_identity
            trace = read(folder / "loss.jsonl")
            assert [row["step"] for row in trace] == list(range(1, 101))
            write_rows(args.out / f"training-{name}.jsonl.gz", trace)
            training[name] = {"manifest": manifest, "model_sha256": digest(folder / "model.safetensors")}
            os.environ["PCL_JEPA"] = str(folder.resolve())
        encoder = Encoder("mpnet" if name == "mpnet" else "jepa", args.device)
        vectors[name] = {split: encoder.encode([r["statement"] for r in groups[split]], args.batch)
                         for split in eval_stages}
        del encoder
        gc.collect()
        print(f"Encoded anchor and validation for {name}", flush=True)
    selection = select({name: vectors[name]["validation"] for name in CANDIDATES},
                       vectors["mpnet"]["validation"], groups["validation"])
    write_json(args.out / "selection.json", selection)
    winner = selection["selected"]
    print(f"Validation selected {winner}", flush=True)
    maps = {}
    for name in CANDIDATES:
        for budget in BUDGETS:
            label = f"{name}-{budget}"
            maps[label] = fit(vectors[name]["anchor"][:budget], vectors["mpnet"]["anchor"][:budget])
            if name == winner:
                maps[label].save(args.out / f"selected-map-{budget}.npz")

    # Test records are first encoded after committing the selection to disk.
    test = groups["test"]
    test_vectors = {}
    for name in model_names:
        if name != "mpnet":
            os.environ["PCL_JEPA"] = str((args.models / name).resolve())
        encoder = Encoder("mpnet" if name == "mpnet" else "jepa", args.device)
        test_vectors[name] = encoder.encode([r["statement"] for r in test], args.batch)
        del encoder
        gc.collect()
    reference = test_vectors["mpnet"]
    arms = {"mpnet": reference, **{f"{name}-0": test_vectors[name] for name in dict.fromkeys(("natural", winner))}}
    for name in CANDIDATES:
        for budget in BUDGETS:
            label = f"{name}-{budget}"
            arms[label] = maps[label](test_vectors[name])
    ranking = {name: retrieve(test, array, reference) for name, array in arms.items()}
    requested_text = {(r["question"], r["statement"]): r for r in test}
    for rows in ranking.values():
        for row, rank in zip(test, rows, strict=True):
            candidate = test[rank["retrieved_index"]]
            key = row["question"], candidate["statement"]
            requested_text.setdefault(key, {**row, "statement": candidate["statement"]})
    if args.device == "cuda":
        torch.cuda.empty_cache()
    reader = Reader(args.device)
    decoder_before = reader.fingerprint()
    path = Path("results/e2/mpnet-projector.pt")
    projector = Projector(reference.shape[-1], reader.embeddings.embedding_dim).to(args.device)
    projector.load_checkpoint(path)
    projector.eval().requires_grad_(False)
    text_outputs = dict(zip(requested_text,
                            reader.generate(list(requested_text.values()), "text", batch_size=args.batch), strict=True))
    print(f"Decoded {len(text_outputs)} distinct text prompts", flush=True)
    results = {}
    for name, array in arms.items():
        direct = reader.generate(test, "latent", projector, array.to(args.device), args.batch)
        scored = []
        for row, rank, raw in zip(test, ranking[name], direct, strict=True):
            statement = test[rank["retrieved_index"]]["statement"]
            text = text_outputs[row["question"], statement]
            scored.append({**row, **rank, "arm": name, "direct": score(row, raw), "text": score(row, text)})
        results[name] = scored
        write_rows(args.out / f"{name}.jsonl.gz", scored)
        print(f"Scored {name}", flush=True)
    oracle = [{**row, **score(row, text_outputs[row["question"], row["statement"]])} for row in test]
    write_rows(args.out / "oracle-text.jsonl.gz", oracle)
    assert reader.fingerprint() == decoder_before
    report = {
        "selection": {name: data["recall_at_1"] for name, data in selection["results"].items()},
        "selected": winner, "decoder_sha256_before_and_after": decoder_before,
        "projector_sha256": digest(path), "training": training,
        "checkpoints": {name: checkpoint_identity(name) for name in ("qwen", "mpnet")},
        "data_sha256": digest(args.data), "source_sha256": digest(Path(__file__)),
        "arms": {name: summarize(rows) for name, rows in results.items()},
        "oracle_text": {field: {
            "n": len(subset), "exact": sum(r["correct"] for r in subset),
            "both": both(subset, lambda r: r["correct"]),
        } for field in FIELDS for subset in [[r for r in oracle if r["field"] == field]]},
        "contrasts": {
            "selected_10_minus_natural_10": contrast(results[f"{winner}-10"], results["natural-10"]),
            "selected_10_minus_selected_0": contrast(results[f"{winner}-10"], results[f"{winner}-0"]),
        },
        "transposition_0739_0793": {arm: [r for r in rows if r["answer"] in ("0739", "0793")]
                                    for arm, rows in results.items()},
        "elapsed_seconds": time.monotonic() - started,
        "artifacts": {file.name: digest(file) for file in sorted(args.out.iterdir())},
    }
    write_json(args.out / "report.json", report)


def score(row, output):
    return {**output, "correct": row["answer"] == output["completion"].strip()}


if __name__ == "__main__":
    main()
