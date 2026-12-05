"""Frozen checkpoint comparison on paired synthetic facts."""
import argparse
from collections import Counter
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

from .models import Encoder, RELEASES, checkpoint

WORLD_SEEDS = (7, 17, 29, 43, 71)
SUBJECTS = 128
DEVELOPMENT_SEEDS = {"bootstrap": 113, "validation": 127}
LABELS = ("amber", "green", "violet", "silver")
MODELS = ("jepa", "mpnet")
BASELINES = ("lexical", "jepa_shuffled", "mpnet_shuffled")
GENERATOR = "e1-v1"
RESAMPLES = 10_000
BOOTSTRAP_SEED = 173
PROBE_CS = (0.01, 0.1, 1.0, 10.0, 100.0)
TEMPLATES = {
    "category": ("The status color of device {s} is {v}.",
                 "Device {s} is marked with the status color {v}."),
    "opaque_code": ("Device {s} has the inventory code {v}.",
                    "The code in the inventory for {s} is {v}."),
    "integer": ("Device {s} registered exactly {v} events.",
                "The event count recorded for {s} was {v}."),
    "decimal": ("Device {s} has a calibration coefficient of {v}.",
                "The recorded calibration coefficient for {s} is {v}."),
    "unit": ("Device {s} reads {q} {v}.",
             "The reading on {s} is reported as {q} {v}."),
    "direction": ("{start} transmits signals to {end}.",
                  "Signals are sent from {start} to {end}."),
    "negation": ("Device {s} {v} the test.",
                 "In the test, device {s} {v}."),
    "effective_date": ("The inspection certificate for {s} takes effect on April {v}.",
                       "April {v} is the first day the inspection certificate for {s} is in effect."),
}
DEVELOPMENT_TEMPLATES = {
    "bootstrap": "{s} carries a {v} status indicator.",
    "validation": "Records list {v} as the status color assigned to {s}.",
}


def streams(seed):
    return [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(4)]


def identifier(rng):
    return "".join(rng.choice(tuple("abcdefghijklmnopqrstuvwxyz"), size=8))


def identifiers(rng, n):
    result = [identifier(rng) for _ in range(n)]
    if len(set(result)) != n:
        raise ValueError("Duplicate subjects in entity partition")
    return result


def code(rng):
    # Fixed leading zero, followed by two letters and three digits.
    letters = "".join(rng.choice(tuple("abcdefghkmnprstuvwxyz"), size=2))
    return f"0{letters}{rng.integers(1000):03d}"


def draw(family, rng):
    match family:
        case "category":
            return str(rng.choice(LABELS))
        case "opaque_code":
            return code(rng)
        case "integer":
            return str(rng.integers(10, 100))
        case "decimal":
            hundredths = int(rng.integers(100, 1000))
            return f"{hundredths // 100}.{hundredths % 100:02d}"
        case "unit":
            return str(rng.choice(("millivolts", "volts", "kilovolts")))
        case "direction":
            return str(rng.choice(("forward", "reverse")))
        case "negation":
            return str(rng.choice(("passed", "did not pass")))
        case "effective_date":
            return str(rng.integers(10, 30))
    raise ValueError(family)


def render(template, fields):
    if fields["v"] == "reverse":
        start, end = fields["o"], fields["s"]
    else:
        start, end = fields["s"], fields.get("o")
    return template.format(**fields, start=start, end=end)


def check_triplet(row, truth):
    family = row["family"]
    true_fields = truth[(row["subject"], family)]
    foil_fields = row["foil_fields"]
    if row["true_fields"] != true_fields or foil_fields["v"] == true_fields["v"]:
        raise ValueError("Fact binding failed generator truth check")
    if set(foil_fields) != set(true_fields) or any(
        foil_fields[key] != value for key, value in true_fields.items() if key != "v"
    ):
        raise ValueError("Foil changed an uncontrolled field")
    reference_template = TEMPLATES[family][row["reference_template"]]
    candidate_template = TEMPLATES[family][1 - row["reference_template"]]
    for key, template, fields in (
        ("reference", reference_template, true_fields),
        ("positive", candidate_template, true_fields),
        ("foil", candidate_template, foil_fields),
    ):
        if row[key] != render(template, fields):
            raise ValueError("Rendered statement failed generator truth check")
        # Directional templates represent endpoint order. Other templates must show the exact value.
        if family != "direction" and fields["v"] not in row[key]:
            raise ValueError("Rendered statement omitted the value")
    if len({row[k] for k in ("reference", "positive", "foil")}) != 3:
        raise ValueError("Identical rendered statements in triplet")


def shuffled_indices(rng, n):
    while True:
        indices = rng.permutation(n)
        if np.all(indices != np.arange(n)):
            return indices


def make_data():
    rows, probe_rows, all_entities = [], [], []
    for split, seed in DEVELOPMENT_SEEDS.items():
        identity, values, _, _ = streams(seed)
        subjects = identifiers(identity, 512 if split == "bootstrap" else 128)
        all_entities.extend(subjects)
        labels = values.permutation(np.tile(LABELS, len(subjects) // len(LABELS)))
        for subject, label in zip(subjects, labels):
            probe_rows.append({
                "split": split, "seed": seed, "subject": subject, "label": str(label),
                "text": DEVELOPMENT_TEMPLATES[split].format(s=subject, v=label),
            })

    for seed in WORLD_SEEDS:
        identity, values, surfaces, shuffle = streams(seed)
        subjects = identifiers(identity, SUBJECTS)
        objects = identifiers(identity, SUBJECTS)
        all_entities.extend(subjects + objects)
        truth = {}
        for family in TEMPLATES:
            for subject, obj in zip(subjects, objects):
                fields = {"s": subject, "v": draw(family, values)}
                if family == "direction":
                    fields["o"] = obj
                if family == "unit":
                    fields["q"] = int(values.integers(10, 100))
                truth[subject, family] = fields
        for family, templates in TEMPLATES.items():
            donors = shuffled_indices(shuffle, SUBJECTS)
            template_order = surfaces.permutation(np.tile([0, 1], SUBJECTS // 2))
            for idx, subject in enumerate(subjects):
                true = truth[subject, family]
                foil = draw(family, values)
                while foil == true["v"]:
                    foil = draw(family, values)
                foil_fields = {**true, "v": foil}
                order = int(template_order[idx])
                row = {
                    "world": seed, "family": family, "subject": subject,
                    "shuffled_reference_subject": subjects[donors[idx]],
                    "true_fields": true, "foil_fields": foil_fields,
                    "reference_template": order,
                    "reference": render(templates[order], true),
                    "positive": render(templates[1 - order], true),
                    "foil": render(templates[1 - order], foil_fields),
                    "scores": {}, "tokens": {},
                }
                check_triplet(row, truth)
                rows.append(row)
                if family == "category":
                    probe_rows.append({
                        "split": "evaluation", "seed": seed, "subject": subject,
                        "label": true["v"], "text": row["reference"],
                    })
    if len(set(all_entities)) != len(all_entities):
        raise ValueError("Entity overlap across partitions")
    development = {row["text"] for row in probe_rows if row["split"] != "evaluation"}
    evaluation = {row[key] for row in rows for key in ("reference", "positive", "foil")}
    if development & evaluation:
        raise ValueError("Rendered record overlap between development and evaluation")
    return rows, probe_rows, all_entities


def token_lists(tokenizer, strings):
    return tokenizer(strings, padding=False, truncation=False).input_ids


def token_audit(encoder, rows, probes, entities, texts):
    tokenizer = encoder.tokenizer
    ids = token_lists(tokenizer, entities)
    if len({tuple(seq) for seq in ids}) != len(ids):
        raise ValueError(f"{encoder.name} tokenization merged distinct identifiers")
    unique_texts = list(dict.fromkeys(texts))
    tokens = dict(zip(unique_texts, token_lists(tokenizer, unique_texts)))
    maximum = max(map(len, tokens.values()))
    if maximum > 64:
        raise ValueError(f"{encoder.name} found evidence above the 64-token cap")
    for row in rows:
        views = [tokens[row[key]] for key in ("reference", "positive", "foil")]
        if len({tuple(seq) for seq in views}) != 3:
            raise ValueError(f"{encoder.name} tokenization merged distinct triplet statements")
        row["tokens"][encoder.name] = list(map(len, views))
    for row in probes:
        row.setdefault("tokens", {})[encoder.name] = len(tokens[row["text"]])
    return {"limit": 64, "max_observed": maximum, "truncation": False,
            "unique_records_checked": len(tokens), "distinct_identifiers_checked": len(ids)}


def measure(positive, foil):
    margin = positive - foil
    return {"positive": positive, "foil": foil, "margin": margin,
            "score": float(margin > 0) + 0.5 * float(margin == 0)}


def lexical_tokens(text):
    return set(re.findall(r"\b\w+\b", text.lower()))


def overlap(a, b):
    return len(a & b) / len(a | b)


def lexical_scores(rows):
    for row in rows:
        ref, pos, foil = (lexical_tokens(row[k]) for k in ("reference", "positive", "foil"))
        row["scores"]["lexical"] = measure(overlap(ref, pos), overlap(ref, foil))


def embedding_scores(rows, vectors, name):
    lookup = {(r["world"], r["family"], r["subject"]): r for r in rows}
    for row in rows:
        donor = lookup[row["world"], row["family"], row["shuffled_reference_subject"]]
        for reference, key in ((row, name), (donor, f"{name}_shuffled")):
            ref = vectors[reference["reference"]]
            positive = float(torch.dot(ref, vectors[row["positive"]]))
            foil = float(torch.dot(ref, vectors[row["foil"]]))
            row["scores"][key] = measure(positive, foil)


def balanced_accuracy(truth, predicted):
    return float(np.mean([np.mean(predicted[truth == label] == label) for label in LABELS]))


def probe(rows, vectors, name):
    inputs = np.stack([vectors[row["text"]].numpy() for row in rows])
    truth = np.array([row["label"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    train, validation, evaluation = (splits == s for s in ("bootstrap", "validation", "evaluation"))
    majority = sorted(LABELS, key=lambda label: (-sum(truth[train] == label), label))[0]
    validation_scores = {}
    best_score = -1
    with threadpool_limits(limits=1):
        for reg in PROBE_CS:
            candidate = LogisticRegression(C=reg, max_iter=1000)
            candidate.fit(inputs[train], truth[train])
            if candidate.n_iter_.max() >= 1000:
                raise RuntimeError("Probe optimization reached iteration limit")
            score = balanced_accuracy(truth[validation], candidate.predict(inputs[validation]))
            validation_scores[str(reg)] = score
            if score > best_score:
                best_score, winner, best_reg = score, candidate, reg
        predictions = winner.predict(inputs[~train])
    for idx, predicted in zip(np.flatnonzero(~train), predictions):
        rows[idx].setdefault("predictions", {})[name] = str(predicted)
        rows[idx]["predictions"]["majority"] = majority
    return {
        "labels": LABELS, "training": "bootstrap", "selection": "validation",
        "selection_rule": "highest validation macro exact accuracy; ties choose smallest C",
        "chosen_C": best_reg, "validation_macro_accuracy_by_C": validation_scores,
        "split_counts": {s: int(np.sum(splits == s)) for s in np.unique(splits)},
        "label_counts": {s: dict(Counter(truth[splits == s].tolist())) for s in np.unique(splits)},
        "evaluation_macro_exact_accuracy": balanced_accuracy(truth[evaluation], predictions[evaluation[~train]]),
        "evaluation_majority_label": majority,
        "evaluation_majority_macro_accuracy": balanced_accuracy(truth[evaluation], np.full(sum(evaluation), majority)),
    }


def group_stats(rows):
    return {
        name: {
            "accuracy": float(np.mean([r["scores"][name]["score"] for r in rows])),
            "mean_margin": float(np.mean([r["scores"][name]["margin"] for r in rows])),
            "ties": sum(r["scores"][name]["margin"] == 0 for r in rows),
            "n": len(rows),
        }
        for name in (*MODELS, *BASELINES)
    }


def summarize(rows, world_seeds=WORLD_SEEDS):
    # Every family shares the same subjects. Collapse families inside each subject
    # before resampling subjects to preserve that dependence.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    by_world, world_vectors = {}, []
    for seed in world_seeds:
        subset = [r for r in rows if r["world"] == seed]
        by_subject = {}
        for row in subset:
            d = row["scores"]["jepa"]["score"] - row["scores"]["mpnet"]["score"]
            by_subject.setdefault(row["subject"], []).append(d)
        if len(by_subject) != SUBJECTS or any(len(d) != len(TEMPLATES) for d in by_subject.values()):
            raise ValueError("Incomplete paired world")
        world_vectors.append(np.array([np.mean(d) for d in by_subject.values()]))
        by_world[str(seed)] = {
            "difference_jepa_minus_mpnet": float(np.mean(world_vectors[-1])),
            "metrics": group_stats(subset),
            "by_family": {f: group_stats([r for r in subset if r["family"] == f]) for f in TEMPLATES},
        }
    world_votes = rng.integers(len(world_seeds), size=(RESAMPLES, len(world_seeds), 1))
    subject_votes = rng.integers(SUBJECTS, size=(RESAMPLES, len(world_seeds), SUBJECTS))
    samples = np.stack(world_vectors)[world_votes, subject_votes].mean(axis=(1, 2))
    low, high = map(float, np.percentile(samples, (2.5, 97.5)))
    mean = float(np.stack(world_vectors).mean())
    if mean >= 0.03 and low > 0:
        decision = "practical JEPA checkpoint advantage under this generator"
    elif low > -0.03 and high < 0.03:
        decision = "similarity within the prespecified three-point resolution"
    else:
        decision = "neither prespecified criterion met"
    return {
        "aggregate": group_stats(rows),
        "by_family_exploratory": {f: group_stats([r for r in rows if r["family"] == f]) for f in TEMPLATES},
        "worlds": by_world, "difference_jepa_minus_mpnet": mean,
        "paired_95_percentile_interval": [low, high], "decision": decision,
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("wb") as out, gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as zipped:
        for row in rows:
            zipped.write((json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/e1"))
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    artifact_names = ("manifest.json", "summary.json", "paired.jsonl.gz", "probes.jsonl.gz")
    if any((args.out / artifact).exists() for artifact in artifact_names):
        parser.error("Output already contains study artifacts; use a new directory")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    rows, probes, entities = make_data()
    manifest = {
        "status": "in_progress", "command": ["python", "-m", "pcl.e1", *sys.argv[1:]],
        "generator": GENERATOR, "e1_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "adapter_source_sha256": hashlib.sha256(Path(__file__).with_name("models.py").read_bytes()).hexdigest(),
        "world_seeds": WORLD_SEEDS, "subjects_per_family_per_world": SUBJECTS,
        "development_seeds": DEVELOPMENT_SEEDS,
        "seed_streams_in_spawn_order": ["entity_partition", "values", "surface_forms", "shuffled_reference"],
        "covered_families": list(TEMPLATES),
        "missing_or_partial_proposed_families": {
            "nonce_identifiers": "Opaque code changes are included. Subject-only foils are absent.",
            "effective_dates_and_successive_versions": "Effective date changes are included. Successive versions and as-of queries are absent.",
            "two_hop_graphs": "No two-hop facts in the checkpoint pilot.",
        },
        "eval_templates": TEMPLATES, "probe_development_templates": DEVELOPMENT_TEMPLATES,
        "probe_scope": "Category only, closed-set transfer to new bindings and templates.",
        "probe_C_grid": PROBE_CS,
        "shuffled_reference": "Independent within-world, within-family subject derangements.",
        "lexical_baseline": "Jaccard over unique lowercased regex word tokens.",
        "probe_estimator": "Scikit-learn L2 logistic regression with intercept and lbfgs.",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": RESAMPLES,
                      "units": "worlds, then subjects jointly across all families"},
        "token_policy": {"truncation": False, "shared_limit": 64},
        "precision": "float32, TF32 disabled on CUDA",
        "batch_size": args.batch_size, "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "versions": {"python": sys.version.split()[0], **{
            pkg: version(pkg) for pkg in ("torch", "transformers", "numpy", "scikit-learn", "huggingface_hub")
        }},
        "models": {},
    }
    for name in MODELS:
        resolved = checkpoint(name)
        parts = resolved.parts
        if "snapshots" not in parts:
            raise ValueError("E1 requires a pinned local snapshot path containing a revision")
        manifest["models"][name] = {
            "repo": RELEASES[name][0], "subfolder": RELEASES[name][1],
            "revision": parts[parts.index("snapshots") + 1],
            "pooling": "last-layer CLS" if name == "jepa" else "last-layer attention-mask mean",
            "scoring": "L2-normalized cosine", "frozen": True,
        }
    write_json(args.out / "manifest.json", manifest)
    start = time.perf_counter()
    lexical_scores(rows)
    texts = list(dict.fromkeys(
        [row[key] for row in rows for key in ("reference", "positive", "foil")]
        + [row["text"] for row in probes]
    ))
    probe_summary = {}
    for name in MODELS:
        print(f"Loading {name}", flush=True)
        encoder = Encoder(name, device)
        manifest["models"][name]["token_audit"] = token_audit(encoder, rows, probes, entities, texts)
        write_json(args.out / "manifest.json", manifest)
        print(f"Encoding {len(texts)} records with {name}", flush=True)
        encoded = encoder.encode(texts, batch_size=args.batch_size)
        if not torch.isfinite(encoded).all() or torch.any(encoded.norm(dim=1) == 0):
            raise ValueError(f"{name} produced non-finite or zero embeddings")
        vectors = dict(zip(texts, torch.nn.functional.normalize(encoded, dim=1)))
        del encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()
        embedding_scores(rows, vectors, name)
        probe_summary[name] = probe(probes, vectors, name)
    summary = summarize(rows)
    summary["closed_set_category_probe_exploratory"] = probe_summary
    write_jsonl(args.out / "paired.jsonl.gz", rows)
    write_jsonl(args.out / "probes.jsonl.gz", probes)
    write_json(args.out / "summary.json", summary)
    manifest["status"] = "complete"
    manifest["elapsed_seconds"] = time.perf_counter() - start
    manifest["files_sha256"] = {
        name: hashlib.sha256((args.out / name).read_bytes()).hexdigest() for name in artifact_names[1:]
    }
    write_json(args.out / "manifest.json", manifest)
    print(f"E1 complete in {manifest['elapsed_seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
