"""Run the fixed E2 digit-probe protocol against the local vector caches."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("jepa", "mpnet")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_codes(path):
    facts = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    train = []
    subjects = {}
    for index, row in enumerate(facts):
        if row["family"] != "code":
            continue
        assert len(row["answer"]) == 4 and set(row["answer"]) <= set("0123456789")
        if row["split"] == "bootstrap":
            train.append(index)
        else:
            assert row["split"] == "evaluation"
            subjects.setdefault(row["subject"], []).append(index)
    pairs = [
        sorted(subjects[subject], key=lambda index: facts[index]["version"])
        for subject in sorted(subjects)
    ]
    assert len(train) == 256 and len(pairs) == 128
    assert all([facts[index]["version"] for index in pair] == [0, 1] for pair in pairs)
    assert set(subjects).isdisjoint(facts[index]["subject"] for index in train)
    return facts, np.array(train), np.array(pairs)


def predict(cache_path, facts, train, pairs, train_labels):
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    assert cache["ids"] == [row["id"] for row in facts]
    vectors = cache["vectors"].numpy().astype(np.float64)
    assert vectors.shape == (len(facts), 768) and np.isfinite(vectors).all()
    scaler = StandardScaler().fit(vectors[train])
    fitted = scaler.transform(vectors[train])
    heldout = scaler.transform(vectors[pairs.flatten()])
    digit_predictions = []
    fit_iterations = []
    for position in range(4):
        model = LogisticRegression(
            C=1, solver="lbfgs", fit_intercept=True, tol=1e-8, max_iter=5000, random_state=7
        ).fit(fitted, train_labels[:, position])
        assert model.n_iter_.max() < model.max_iter
        fit_iterations.append(int(model.n_iter_.max()))
        digit_predictions.append(model.predict(heldout).reshape(pairs.shape))
    predictions = np.stack(digit_predictions, axis=-1)
    return predictions, fit_iterations


def metrics(matches):
    exact = matches.all(axis=-1)
    return np.concatenate([exact[..., None], matches, matches.mean(axis=-1, keepdims=True)], axis=-1)


def pack_score(matches):
    values = metrics(matches)
    exact_per_pair = values[..., 0].sum(axis=1).astype(int)
    return {
        "exact_hits": int(values[..., 0].sum()),
        "position_hits": matches.sum(axis=(0, 1)).tolist(),
        "mean_digit_hits": int(matches.sum()),
        "rates": values.mean(axis=(0, 1)).tolist(),
        "pairs_by_exact_hits": np.bincount(exact_per_pair, minlength=3).tolist(),
    }


def pack_contrast(matches, reference, resamples):
    pair_differences = (metrics(matches) - metrics(reference)).mean(axis=1)
    bootstrap = pair_differences[resamples].mean(axis=1)
    return {
        "estimate": pair_differences.mean(axis=0).tolist(),
        "percentile_95": np.quantile(bootstrap, [0.025, 0.975], axis=0).T.tolist(),
    }


def write_audit(path, facts, pairs, wrong_pairs, predictions, matches):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for i, (pair, wrong_pair) in enumerate(zip(pairs, wrong_pairs, strict=True)):
            versions = []
            for j, (index, wrong_index) in enumerate(zip(pair, wrong_pair, strict=True)):
                fact, donor = facts[index], facts[wrong_index]
                versions.append({
                    "id": fact["id"], "version": fact["version"], "gold": fact["answer"],
                    "vectors": {"intact": fact["id"], "wrong": donor["id"]},
                    "donor_gold": donor["answer"],
                    "predictions": {
                        name: {
                            "code": "".join(codes[i, j]),
                            "exact": bool(matches[name][i, j].all()),
                            "digits_correct": matches[name][i, j].tolist(),
                        }
                        for name, codes in predictions.items()
                    },
                })
            out.write(json.dumps({"subject": facts[pair[0]]["subject"], "versions": versions}) + "\n")


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    e2 = ROOT / "results" / "e2"
    output = ROOT / "results" / "digit_probe"
    facts_path = e2 / "facts.jsonl"
    manifest = json.loads((e2 / "manifest.json").read_text(encoding="utf-8"))
    assert sha256(facts_path) == manifest["facts_sha256"]
    facts, train, pairs = read_codes(facts_path)
    wrong_pairs = np.roll(pairs, -1, axis=0)
    assert np.array_equal(np.sort(wrong_pairs.flatten()), np.sort(pairs.flatten()))
    assert all(
        facts[index]["subject"] != facts[donor]["subject"]
        and facts[index]["version"] == facts[donor]["version"]
        and facts[index]["answer"] != facts[donor]["answer"]
        for index, donor in zip(pairs.flat, wrong_pairs.flat, strict=True)
    )

    train_labels = np.array([list(facts[index]["answer"]) for index in train])
    heldout = np.array([[list(facts[index]["answer"]) for index in pair] for pair in pairs])
    majority_counts = [Counter(train_labels[:, position]) for position in range(4)]
    majority = [min(counts, key=lambda digit: (-counts[digit], digit)) for counts in majority_counts]
    predictions = {"majority": np.broadcast_to(majority, heldout.shape)}
    artifacts = {"facts.jsonl": sha256(facts_path)}
    iterations = {}
    with threadpool_limits(limits=2):
        for arm in ARMS:
            cache = e2 / f"{arm}-vectors.pt"
            artifacts[cache.name] = sha256(cache)
            predictions[f"{arm}_intact"], iterations[arm] = predict(
                cache, facts, train, pairs, train_labels
            )
            predictions[f"{arm}_wrong"] = np.roll(predictions[f"{arm}_intact"], -1, axis=0)
        threadpools = [pool["num_threads"] for pool in threadpool_info()]
        assert all(count <= 2 for count in threadpools)
        matches = {name: codes == heldout for name, codes in predictions.items()}
        resamples = np.random.default_rng(7251).integers(len(pairs), size=(10000, len(pairs)))
        comparisons = [(f"{arm}_intact", control) for arm in ARMS
                       for control in ("majority", f"{arm}_wrong")]
        comparisons.append(("jepa_intact", "mpnet_intact"))
        contrasts = {
            f"{arm}_minus_{reference}": pack_contrast(matches[arm], matches[reference], resamples)
            for arm, reference in comparisons
        }

    output.mkdir(exist_ok=True)
    audit = output / "paired_predictions.jsonl"
    write_audit(audit, facts, pairs, wrong_pairs, predictions, matches)
    summary = {
        "status": "completed", "device": "cpu", "threads_limit": 2,
        "torch_threads": torch.get_num_threads(), "library_threads": threadpools,
        "libraries": {"numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__},
        "train_codes": len(train), "heldout_codes": pairs.size, "heldout_pairs": len(pairs),
        "metric_order": ["exact", "digit_1", "digit_2", "digit_3", "digit_4", "mean_digit"],
        "majority_code": "".join(majority),
        "iterations": iterations, "e2_input_sha256": artifacts,
        "source_sha256": sha256(Path(__file__)), "audit_sha256": sha256(audit),
        "scores": {name: pack_score(hit) for name, hit in matches.items()},
        "contrasts": contrasts,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
