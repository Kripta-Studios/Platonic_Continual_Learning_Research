"""Select factual text renderings and measure frozen reader compatibility."""
import argparse
import gc
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn.functional import cosine_similarity
import transformers

from pcl.alignment import fit
from pcl.models import Encoder
from pcl.reader import COLORS, Projector, Reader, checkpoint_identity, digest, write_json, write_rows


SEED = 29831
BOOTSTRAP_SEED = 29832
VIEWS = {
    "canonical": "The {field} of unit {subject} is {value}.",
    "subject_first": "Unit {subject} has {field} {value}.",
    "value_first": "{value} is the {field} recorded for unit {subject}.",
    "field_record": "Unit {subject}. Recorded {field}: {value}.",
}
FAMILIES = {"category": "color", "code": "access code"}


def render(view, subject, field, value):
    return VIEWS[view].format(subject=subject, field=field, value=value)


def build_facts(prior):
    rng = random.Random(SEED)
    excluded = {int(row["answer"]) for row in prior if row["family"] == "code"}
    codes = iter(rng.sample([number for number in range(10_000) if number not in excluded], 428))
    rows = {}
    for split, count in (("anchor", 150), ("validation", 150), ("test", 128)):
        rows[split] = []
        for i in range(count):
            for family, field in FAMILIES.items():
                # Color and code use separate identifier namespaces.
                field_tag = "C" if family == "category" else "X"
                subject = f"VS{split[0].upper()}{field_tag}{i:03d}"
                value = rng.choice(COLORS) if family == "category" else f"{next(codes):04d}"
                rows[split].append({
                    "id": subject, "subject": subject, "split": split, "family": family,
                    "field": field, "answer": value,
                    "question": f"Which {field} is recorded for unit {subject}?",
                    "statement": render("canonical", subject, field, value),
                })
    all_rows = [row for split in rows.values() for row in split]
    assert len({row["subject"] for row in all_rows}) == len(all_rows)
    assert not {row["subject"] for row in all_rows} & {row["subject"] for row in prior}
    return rows


def fit_matrix(source, reference, n):
    x, y = source[:n].double(), reference[:n].double()
    source_rms = (x - x.mean(0)).square().mean().sqrt()
    reference_rms = (y - y.mean(0)).square().mean().sqrt()
    scale = reference_rms / source_rms
    mapping = fit(x * scale, y, penalty=0.1)
    matrix = scale * mapping.weight
    offset = mapping.target_mean - mapping.source_mean @ mapping.weight
    return matrix, offset, {"rank": mapping.rank, "source_scale": scale.item()}


def wilson(successes, n):
    p = successes / n
    z = 1.959963984540054
    denominator = 1 + z**2 / n
    half_width = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    center = p + z**2 / (2 * n)
    return [max(0.0, (center - half_width) / denominator),
            min(1.0, (center + half_width) / denominator)]


def summarize(rows):
    groups = {"all": rows, **{family: [r for r in rows if r["family"] == family]
                              for family in FAMILIES}}
    return {
        family: {
            "n": len(items),
            "correct": (successes := sum(row["correct"] for row in items)),
            "accuracy": successes / len(items),
            "wilson_95": wilson(successes, len(items)),
            "mean_reference_cosine": float(np.mean([row["reference_cosine"] for row in items])),
        }
        for family, items in groups.items()
    }


def paired(output, left, right):
    assert [r["id"] for r in output[left]] == [r["id"] for r in output[right]]
    scores = np.array([int(a["correct"]) - int(b["correct"])
                       for a, b in zip(output[left], output[right], strict=True)])
    families = np.array([r["family"] for r in output[left]])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    result = {}
    draws = []
    for family in FAMILIES:
        diff = scores[families == family]
        samples = rng.choice(diff, size=(10_000, len(diff))).mean(axis=1)
        draws.append(samples)
        result[family] = {"difference": float(diff.mean()),
                          "paired_bootstrap_95": np.quantile(samples, [.025, .975]).tolist()}
    result["all"] = {"difference": float(scores.mean()),
                     "paired_bootstrap_95": np.quantile(np.mean(draws, axis=0), [.025, .975]).tolist()}
    return result


def encode_splits(encoder, rows, views, batch_size):
    output = {}
    for view in views:
        output[view] = {}
        for split, items in rows.items():
            texts = [render(view, r["subject"], r["field"], r["answer"]) for r in items]
            output[view][split] = encoder.encode(texts, batch_size)
    return output


def score(reader, projector, rows, raw, target, view, batch_size, mapping=None):
    vectors = raw
    if mapping is not None:
        matrix, offset, _ = mapping
        vectors = (raw.double() @ matrix + offset).float()
    cosines = cosine_similarity(vectors, target).tolist()
    results = reader.predict(rows, "latent", projector, vectors.to(reader.device), batch_size)
    for result, cosine in zip(results, cosines, strict=True):
        result["reference_cosine"] = cosine
        result["encoder_input"] = render(view, result["subject"], result["field"], result["answer"])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2", type=Path, default=Path("results/e2"))
    parser.add_argument("--out", type=Path, default=Path("results/view_search"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    projector_path = args.e2 / "mpnet-projector.pt"
    prior_path = args.e2 / "facts.jsonl"
    prior = [json.loads(line) for line in prior_path.read_text(encoding="utf-8").splitlines()]
    rows = build_facts(prior)
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "facts.jsonl", [row for split in rows.values() for row in split])
    capsule = Path(__file__).parent
    write_json(args.out / "manifest.json", {
        "command": ["python", "-m", "pcl.view_search", *sys.argv[1:]],
        "torch": torch.__version__, "transformers": transformers.__version__,
        "numpy": np.__version__, "device": torch.cuda.get_device_name(),
        "checkpoints": {name: checkpoint_identity(name) for name in ("jepa", "mpnet", "qwen")},
        "e2_projector_sha256": digest(projector_path),
        "e2_facts_sha256": digest(prior_path),
        "facts_sha256": digest(args.out / "facts.jsonl"),
        "source_sha256": {name: digest(capsule / name) for name in
                          ("view_search.py", "alignment.py", "reader.py", "models.py")},
        "seed": SEED, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": 10_000,
        "views": VIEWS, "batch_size": args.batch_size,
        "fitted_anchor_counts": [10, 300], "ridge_penalty": 0.1,
        "selection_order": ["10-anchor validation exact accuracy", "mean paired cosine", "view order"],
        "split_sizes": {split: len(items) for split, items in rows.items()},
    })
    dev = "cuda"
    native = encode_splits(Encoder("mpnet", dev), rows, ("canonical",), args.batch_size)["canonical"]
    jepa = encode_splits(Encoder("jepa", dev), rows, VIEWS, args.batch_size)
    gc.collect()
    torch.cuda.empty_cache()
    reader = Reader(dev)
    projector = Projector(native["anchor"].shape[1], reader.decoder.config.hidden_size)
    projector.load_checkpoint(projector_path)
    projector.to(dev).eval().requires_grad_(False)
    validation = {}
    maps = {}
    for view in VIEWS:
        maps[view] = {n: fit_matrix(jepa[view]["anchor"], native["anchor"], n) for n in (10, 300)}
        result = score(reader, projector, rows["validation"], jepa[view]["validation"],
                       native["validation"], view, args.batch_size, maps[view][10])
        write_rows(args.out / f"validation-{view}.jsonl", result)
        validation[view] = summarize(result)
        print(f"validation {view}: {validation[view]['all']['accuracy']:.3f}", flush=True)
    selected = max(VIEWS, key=lambda view: (validation[view]["all"]["accuracy"],
                                            validation[view]["all"]["mean_reference_cosine"]))
    write_json(args.out / "selection.json", {"view": selected, "validation": validation})
    for label, view in (("base", "canonical"), ("selected", selected)):
        for n in (10, 300):
            matrix, offset, meta = maps[view][n]
            np.savez_compressed(args.out / f"{label}-map-{n}.npz",
                                matrix=matrix.numpy(), offset=offset.numpy(), view=view, **meta)
    print(f"Selected {selected}", flush=True)
    native_test = native["test"]
    results = {"mpnet": score(reader, projector, rows["test"], native_test, native_test,
                             "canonical", args.batch_size)}
    write_rows(args.out / "test-mpnet.jsonl", results["mpnet"])
    print("test mpnet complete", flush=True)
    for label, view in (("base", "canonical"), ("selected", selected)):
        for n in (0, 10, 300):
            name = f"{label}-{n}"
            results[name] = score(reader, projector, rows["test"], jepa[view]["test"], native_test,
                                  view, args.batch_size, maps[view].get(n))
            write_rows(args.out / f"test-{name}.jsonl", results[name])
            print(f"test {name} complete", flush=True)
    contrasts = [("base-10", "base-0"), ("selected-10", "selected-0"),
                 ("selected-0", "base-0"), ("selected-10", "base-10"),
                 ("selected-300", "base-300"), ("base-300", "base-10"),
                 ("selected-300", "selected-10")]
    contrasts.extend((name, "mpnet") for name in results if name != "mpnet")
    write_json(args.out / "report.json", {
        "selected_view": selected,
        "test": {name: summarize(items) for name, items in results.items()},
        "paired": {f"{left} minus {right}": paired(results, left, right) for left, right in contrasts},
        "map_fit": {view: {n: maps[view][n][2] for n in (10, 300)} for view in VIEWS},
        "seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    main()
