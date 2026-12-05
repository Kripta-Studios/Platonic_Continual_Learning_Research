"""Budgeted, closed-loop recovery on the fixed synthetic frozen-stream archives."""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import gc
import hashlib
import heapq
from pathlib import Path
import random
import time

import numpy as np
import torch

from .exact_codes import ROOT, read_rows, sha256, write_archive, write_json
from .latent_store import LatentStore
from .models import Encoder
from .reader import checkpoint_identity

SEED = 71632
BUDGETS = (16, 32, 64)
BEAM = 2
ONEHOT = np.eye(10, dtype=np.float32)


def digit_matrix(codes):
    return np.array([[int(digit) for digit in code] for code in codes], dtype=np.int8)


def digit_onehot(codes):
    return ONEHOT[digit_matrix(codes)].reshape(-1, 40)


def normalized(vectors):
    return torch.nn.functional.normalize(vectors.to(torch.bfloat16).float()).numpy()


def ridge_fit(source, target):
    x, y = torch.from_numpy(source).double(), torch.from_numpy(target).double()
    mx, my = x.mean(0), y.mean(0)
    x, y = x - mx, y - my
    gram = x.T @ x
    reg = 0.1 * gram.diagonal().mean()
    gram.diagonal().add_(reg)
    weight = torch.linalg.solve(gram, x.T @ y)
    return weight.float().numpy(), (my - mx @ weight).float().numpy(), float(reg)


def corrupt(code, rng, count):
    digits = list(code)
    for position in rng.sample(range(4), count):
        digits[position] = rng.choice([digit for digit in "0123456789" if digit != digits[position]])
    return "".join(digits)


def calibrate(encoder, lane, anchors, batch_size, render):
    subject_code = [(row["subject"], row["answer"]) for row in anchors]
    rng = random.Random(SEED)
    hypotheses = [(subject, corrupt(code, rng, count))
                  for subject, code in subject_code for count in (1, 1, 2, 2)]
    vectors = normalized(encoder.encode([render(lane, *pair) for pair in subject_code + hypotheses], batch_size))
    source, perturbed = np.split(vectors, [len(anchors)])
    labels = digit_onehot([code for _, code in subject_code])
    residual = np.repeat(source, 4, axis=0) - perturbed
    scale = float(np.sqrt(np.mean(np.square(residual))))
    guessed = digit_onehot([code for _, code in hypotheses])
    initial = ridge_fit(source, labels)
    correction = ridge_fit(np.concatenate((residual / scale, guessed), axis=1), np.repeat(labels, 4, axis=0))
    return initial, correction, scale


def top_codes(digit_scores, count):
    """Enumerate only the best few combinations of the four digit rankings."""
    order = np.argsort(-digit_scores, axis=1, kind="stable")

    def hypothesis(ranks):
        codes = order[np.arange(4), ranks]
        score = float(digit_scores[np.arange(4), codes].sum())
        return -score, "".join(map(str, codes)), ranks

    begin = (0, 0, 0, 0)
    seen = {begin}
    pending = [hypothesis(begin)]
    result = []
    for _ in range(count):
        _score, code, ranks = heapq.heappop(pending)
        result.append(code)
        for position, rank in enumerate(ranks):
            if rank < 9:
                adjacent = ranks[:position] + (rank + 1,) + ranks[position + 1:]
                if adjacent not in seen:
                    seen.add(adjacent)
                    heapq.heappush(pending, hypothesis(adjacent))
    return result

def edits(code):
    for left, right in itertools.combinations(range(4), 2):
        digits = list(code)
        if digits[left] != digits[right]:
            digits[left], digits[right] = digits[right], digits[left]
            yield "".join(digits)
    for digit in "0123456789":
        for position, old in enumerate(code):
            if digit != old:
                yield code[:position] + digit + code[position + 1:]


def beam_codes(scored):
    return sorted(scored, key=lambda code: (-scored[code], code))[:BEAM]


def proposals(mode, state, target, bank, correction, scale):
    choices = []
    if mode == "edits":
        for code in beam_codes(state["scores"]):
            choices.append(list(edits(code)))
        return list(dict.fromkeys(code for group in itertools.zip_longest(*choices) for code in group if code))
    weight, offset, _ = correction
    ranked = {}
    for parent in beam_codes(state["scores"]):
        residual = (target - bank[(state["subject"], parent)]) / scale
        pred = (np.concatenate((residual, digit_onehot([parent])[0])) @ weight + offset).reshape(4, 10)
        combo = top_codes(pred, 4)
        options = list(dict.fromkeys([*edits(parent), *combo]))
        scores = pred[np.arange(4), digit_matrix(options)].sum(axis=1)
        reference = pred[np.arange(4), digit_matrix([parent])[0]].sum()
        for option, score in zip(options, scores, strict=True):
            improvement = float(score - reference)
            ranked[option] = max(ranked.get(option, -np.inf), improvement)
    return sorted(ranked, key=lambda code: (-ranked[code], code))


def run_search(encoder, lane, requests, targets, mode, initial, correction, scale, batch_size, render,
               progress=True):
    started = time.perf_counter()
    init_weight, init_offset, _ = initial
    vectors = {}
    states = []
    for row, digit_scores in zip(requests, (targets @ init_weight + init_offset).reshape(-1, 4, 10), strict=True):
        states.append({"subject": row["subject"], "ordering": top_codes(digit_scores, max(BUDGETS)), "scores": {},
                       "milestones": {}, "trace": []})
    total_physical = total_batches = 0
    encoder_seconds = 0.0
    costs_by_budget = {}
    for limit in BUDGETS:
        round_choices = []
        physical = {}
        for state, target in zip(states, targets, strict=True):
            source = proposals(mode, state, target, vectors, correction, scale) if state["scores"] else []
            choices = []
            remaining = limit - len(state["scores"])
            fallback = iter(state["ordering"])
            for candidate in itertools.chain(source, fallback):
                if candidate in state["scores"] or candidate in choices:
                    continue
                choices.append(candidate)
                key = state["subject"], candidate
                if key not in vectors:
                    physical[key] = None
                if len(choices) == remaining:
                    break
            assert len(choices) == remaining
            round_choices.append(choices)
        if physical:
            calls = list(physical)
            before = time.perf_counter()
            representations = normalized(encoder.encode([render(lane, *pair) for pair in calls], batch_size))
            encoder_seconds += time.perf_counter() - before
            total_physical += len(calls)
            total_batches += (len(calls) + batch_size - 1) // batch_size
            vectors.update(zip(calls, representations, strict=True))
        for state, target, choices in zip(states, targets, round_choices, strict=True):
            features = np.stack([vectors[(state["subject"], code)] for code in choices])
            cosine = np.einsum("nd,d->n", features, target)
            state["scores"].update(zip(choices, map(float, cosine), strict=True))
            winner, runner_up = beam_codes(state["scores"])
            top_score = state["scores"][winner]
            current = {"budget": limit, "hypothesis": winner, "cosine": top_score,
                       "runner_up": runner_up, "cosine_margin": top_score - state["scores"][runner_up],
                       "top_score_ties": sum(score == top_score for score in state["scores"].values())}
            state["trace"].append(current)
            state["milestones"][limit] = current
        costs_by_budget[limit] = {"physical_hypotheses": total_physical,
                                  "encoder_batches": total_batches,
                                  "elapsed_seconds": time.perf_counter() - started,
                                  "encode_seconds": encoder_seconds}
        if progress:
            print(f"{lane} {mode}: {limit} hypotheses per question, {total_physical} physical encodes", flush=True)
    wall_seconds = time.perf_counter() - started
    rows = []
    for row, state in zip(requests, states, strict=True):
        rank = sorted(state["scores"], key=lambda code: (-state["scores"][code], code))
        scored_candidates = state["scores"]
        rows.append({
            **row, "lane": lane, "method": mode,
            "trace": state["trace"],
            "milestones": state["milestones"],
            "considered_answer": row["answer"] in scored_candidates,
            "final_answer_rank": rank.index(row["answer"]) + 1 if row["answer"] in scored_candidates else None,
        })
    costs = {"physical_hypotheses": total_physical, "encoder_batches": total_batches,
             "candidate_scores": len(requests) * max(BUDGETS), "elapsed_seconds": wall_seconds,
             "encode_seconds": encoder_seconds, "by_budget": costs_by_budget,
             "mean_batched_elapsed_seconds_per_question": wall_seconds / len(requests)}
    return rows, costs


def isolated_measure(encoder, lane, panel, targets, method, initial, correction, scale, batch_size, render):
    timings = []
    for i, row in enumerate(panel):
        predicted, measure = run_search(encoder, lane, [row], targets[i:i + 1], method, initial,
                                        correction, scale, batch_size, render, progress=False)
        timings.append({"query_id": row["query_id"], "by_budget": measure["by_budget"],
                        "milestones": predicted[0]["milestones"]})
    return {
        "queries": timings,
        "duration_quantiles_seconds": {
            budget: np.quantile([item["by_budget"][budget]["elapsed_seconds"] for item in timings],
                                [0.5, 0.95]).tolist()
            for budget in BUDGETS
        },
    }


def probe(lane, panel, targets, initial):
    started = time.perf_counter()
    weight, offset, _ = initial
    judges = (targets @ weight + offset).reshape(-1, 4, 10)
    outcomes = ["".join(str(digit) for digit in row) for row in judges.argmax(axis=-1)]
    elapsed = time.perf_counter() - started
    rows = []
    for row, outcome in zip(panel, outcomes, strict=True):
        step = {"budget": 0, "hypothesis": outcome}
        rows.append({**row, "lane": lane, "method": "positional-probe", "trace": [step],
                     "milestones": {0: step}})
    return rows, {"physical_hypotheses": 0, "encoder_batches": 0, "candidate_scores": 0,
                  "elapsed_seconds": elapsed,
                  "mean_batched_elapsed_seconds_per_question": elapsed / len(rows)}


def count(rows):
    results = {}
    for row in rows:
        for budget, step in row["milestones"].items():
            for cohort in (row["panel"], f"{row['panel']}/leading-zero" if row["answer"].startswith("0")
                           else f"{row['panel']}/other"):
                key = f"{row['lane']}/{row['method']}/{budget}/{cohort}"
                counter = results.setdefault(key, Counter())
                counter.update(n=1, correct=step["hypothesis"] == row["answer"])
    return results


def paired_subject_contrasts(rows):
    by_method = {}
    for row in rows:
        if row["panel"] == "stream":
            by_method.setdefault(row["method"], {})[row["query_id"]] = row
    treatment = by_method["learned-correction"]
    results = {}
    for method, budget in (("edits", 64), ("positional-probe", 0)):
        control = by_method[method]
        assert treatment.keys() == control.keys()
        scores = {}
        for query_id, row in treatment.items():
            first = row["milestones"][64]["hypothesis"] == row["answer"]
            second = control[query_id]["milestones"][budget]["hypothesis"] == row["answer"]
            scores.setdefault(row["subject"], []).append(int(first) - int(second))
        subject_scores = np.array([np.mean(group) for group in scores.values()])
        rng = np.random.default_rng(SEED + 1)
        bootstrap = rng.choice(subject_scores, (10_000, len(subject_scores))).mean(axis=1)
        results[method] = {
            "subjects": len(scores), "difference": float(subject_scores.mean()),
            "paired_subject_bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        }
    return results


def verify_e2(path):
    ledger = ROOT / "results/SHA256SUMS"
    for line in ledger.read_text(encoding="utf-8").splitlines():
        checksum, relative = line.split("  ", 1)
        if ROOT / relative == path:
            if sha256(path) == checksum:
                return checksum
            break
    raise ValueError("E2 archive checksum missing or changed")


def main():
    from .frozen_stream import payload_digest
    from .global_inversion import (
        ARCHIVE_PAYLOAD_SHA, ARCHIVE_SHA, LANES, SOURCE_DB, VALUE_FIRST, WORK,
        bounded_targets, candidate_statement, fixture_rows, load_targets, prepare_targets, read_vectors,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/iterative_inversion")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--lane", choices=LANES, action="append")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not SOURCE_DB.is_file():
        raise FileNotFoundError("Run fixed pooled target setup before iterative recovery")
    with LatentStore(SOURCE_DB) as store:
        if {lane: payload_digest(store, lane) for lane in ARCHIVE_PAYLOAD_SHA} != ARCHIVE_PAYLOAD_SHA:
            raise ValueError("Archived pooled target payloads differ")
    e2_path = ROOT / "results/e2/facts.jsonl"
    e2_hash = verify_e2(e2_path)
    anchors = [row for row in read_rows(e2_path) if row["family"] == "code" and row["split"] == "bootstrap"]
    events, full = load_targets()
    requests, cohort = bounded_targets(full)
    fixtures = fixture_rows()
    assert not {row["answer"] for row in anchors} & {row["answer"] for row in requests[LANES[0]] + fixtures}
    args.out.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    for lane in args.lane or LANES:
        encoder_name = lane.split("/")[0]
        before = time.perf_counter()
        encoder = Encoder(encoder_name, args.device)
        model_load_seconds = time.perf_counter() - before
        # Both scorers reuse the same derived canonical records.
        prepare_targets(encoder, lane, requests[lane], events, args.batch_size)
        targets = read_vectors(lane, requests[lane])
        raw_panel = requests[lane]
        if lane != VALUE_FIRST:
            targets = torch.cat((targets, read_vectors(lane, fixtures)))
            raw_panel = raw_panel + fixtures
        panel = [{"query_id": row["id"], "accepted_id": row["evidence_id"], "subject": row["subject"],
                  "answer": row["answer"], "cohort": row["cohort"],
                  "cutoff": row.get("cutoff"), "at": row.get("at"), "panel": "fixture" if row["id"].startswith("pair-") else "stream"}
                 for row in raw_panel]
        target_hash = sha256_bytes(targets)
        targets = normalized(targets)
        before = time.perf_counter()
        initial, correction, scale = calibrate(encoder, lane, anchors, args.batch_size, candidate_statement)
        fit_seconds = time.perf_counter() - before
        predictions, probe_cost = probe(lane, panel, targets, initial)
        costs = {"positional-probe": probe_cost}
        for method in ("edits", "learned-correction"):
            rows, cost = run_search(encoder, lane, panel, targets, method, initial, correction, scale,
                                    args.batch_size, candidate_statement)
            predictions.extend(rows)
            costs[method] = cost
            costs[method]["isolated"] = isolated_measure(
                encoder, lane, panel, targets, method, initial, correction, scale, args.batch_size,
                candidate_statement,
            )
        del encoder
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
        filename = lane.replace("/", "-")
        archive = args.out / f"{filename}-predictions.jsonl.gz"
        write_archive(archive, predictions)
        write_json(args.out / f"{filename}-report.json", {
            "lane": lane, "stream_archive_sha256": ARCHIVE_SHA, "e2_sha256": e2_hash,
            "target_payloads_sha256_in_query_order": target_hash, "implementation_sha256": sha256(Path(__file__)),
            "checkpoint": checkpoint_identity(encoder_name), "device": args.device, "cohort": cohort,
            "batch_size": args.batch_size, "seed": SEED, "budgets": BUDGETS, "beam": BEAM,
            "anchor_codes": len(anchors), "perturbations": 4 * len(anchors),
            "fit_seconds": fit_seconds, "model_load_seconds": model_load_seconds, "initial_penalty": initial[2],
            "correction_penalty": correction[2], "residual_rms": scale, "costs": costs,
            "summary": count(predictions), "paired_subject_contrasts": paired_subject_contrasts(predictions),
            "prediction_archive_sha256": sha256(archive),
        })


def sha256_bytes(vectors):
    return hashlib.sha256(vectors.contiguous().view(torch.uint8).numpy()).hexdigest()


if __name__ == "__main__":
    main()
