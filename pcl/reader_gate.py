"""Phase 3 text-only reader capacity and selective-reading benchmark."""

import argparse
import gc
import gzip
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from .binding_data import examples
from .hardware import vram_cap
from .reader import Reader, write_json
from .stream_v2 import long_passages, world

MODELS = {"qwen3-0.6b": "qwen", "qwen3-1.7b": "qwen17"}


def score_answer(raw, gold, thinking=False):
    # An unterminated chain of thought contains no final answer.
    answer = raw.partition("</think>")[2] if thinking else raw
    exact = answer.strip() == gold.strip()
    folded = answer.strip().casefold() == gold.strip().casefold()
    return {
        "prediction": answer.strip(),
        "correct_raw": exact,
        "correct_casefold": folded,
    }


def passages(tokenizer, seed, length):
    for p in long_passages(tokenizer, seed, length):
        alias, _, cases = world(p["id"])
        yield dict(
            p,
            statement=p["text"],
            item=p["id"],
            pair_id=p["id"],
            subject=next(iter(alias.values())),
            first_hop=cases[0][-1],
            stale=[cases[2][-1], cases[3][-1]],
        )


def selective_text(row, tokenizer, budget):
    """Two lexical retrieval hops over passages; retain source order for reading."""
    sentences = row["sentences"]
    chunks = []
    current = []
    length = 0
    for sentence in sentences:
        size = len(tokenizer.encode(sentence, add_special_tokens=False))
        if current and length + size > 100:
            chunks.append(" ".join(current))
            current, length = [], 0
        current.append(sentence)
        length += size
    if current:
        chunks.append(" ".join(current))
    tokens = [set(re.findall(r"\w+", s.casefold())) for s in chunks]
    query = set(re.findall(r"\w+", row["question"].casefold()))
    df = {term: sum(term in bag for bag in tokens) for term in set.union(*tokens)}
    idf = {term: np.log1p(len(tokens) / freq) for term, freq in df.items()}

    def rank(terms):
        return sorted(
            range(len(tokens)), key=lambda i: -sum(idf[t] for t in terms & tokens[i])
        )

    first = rank(query)
    expansion = set().union(*(tokens[i] for i in first[:2]))
    candidates = list(dict.fromkeys(first[:2] + rank(expansion | query)))
    selected = []
    for i in candidates:
        candidate = sorted(selected + [i])
        text = " ".join(chunks[j] for j in candidate)
        if len(tokenizer.encode(text, add_special_tokens=False)) <= budget:
            selected = candidate
        if len(selected) == 10:
            break
    return " ".join(chunks[j] for j in selected)


def failure_category(row, score):
    p = score["prediction"].casefold()
    if score["correct_raw"]:
        return "correct"
    if score["correct_casefold"]:
        return "capitalization"
    if row["subject"] and p in (
        row["subject"].casefold(),
        row["subject"].split()[0].casefold(),
    ):
        return "subject_echo"
    if p == row.get("first_hop", "\0").casefold():
        return "first_hop"
    if p in [s.casefold() for s in row.get("stale", [])]:
        return "stale"
    if "**" in p or "is based in" in p or row["answer"].casefold() in p:
        return "format"
    return "other"


def reader_choice(cells, hardware):
    for decoder, outcome in (("qwen", "0.2"), ("qwen17", "0.1")):
        binding_pass = any(
            r["decoder"] == decoder
            and r["arm"] == "text"
            and r["dataset"] == "binding"
            and not r["thinking"]
            and r["accuracy"] >= 0.80
            for r in cells
        )
        eligible = [
            r
            for r in cells
            if binding_pass
            and r["decoder"] == decoder
            and r["arm"] == "text"
            and r["dataset"] == "longstream-2048"
            and r["accuracy"] >= 0.8
        ]
        if eligible:
            choice = min(eligible, key=lambda x: x["thinking"])
            if decoder == "qwen" and not choice["thinking"]:
                outcome = "direct-0.6b"
            return dict(
                outcome=outcome,
                target_decoder=decoder,
                thinking=choice["thinking"],
                target_decoder_ghw_pass=hardware["models"][decoder]["ghw_pass"],
            )
    closed = any(
        r["decoder"] == "qwen17"
        and r["arm"] == "text"
        and r["thinking"]
        and r["dataset"] == "longstream-2048"
        and r["accuracy"] < 0.70
        for r in cells
    )
    return dict(
        outcome="0.3" if closed else "below-admission-floor",
        target_decoder=None,
        target_decoder_ghw_pass=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-0b", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--models", default=",".join(MODELS), choices=[",".join(MODELS)]
    )
    parser.add_argument("--thinking", choices=["both"], default="both")
    parser.add_argument(
        "--datasets",
        default="binding,longstream-1024,longstream-2048",
        choices=["binding,longstream-1024,longstream-2048"],
    )
    parser.add_argument("--selective-ktok", default="300,1000", choices=["300,1000"])
    args = parser.parse_args()
    out = args.out if args.out.suffix == ".json" else args.out / "reader0-ep31.json"
    from .breakeven import StageBudget, require_engineering_gate
    from scripts.verify_phase3 import check_system

    require_engineering_gate(args.out.parent)
    hardware = json.loads((args.out.parent / "sys0-breakeven.json").read_bytes())
    if not hardware["pass"] or not check_system(hardware):
        raise ValueError("G-SYS-0 must pass before reader evaluation")
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"cells": [], "decoder_sha256": {}}
    budget = StageBudget("reader0", 0.5, 2 * 2 * (2 * 512 + 2 * 4 * 256))
    with gzip.open(out.with_suffix(".jsonl.gz"), "xt", encoding="utf-8") as file:
        for decoder in MODELS.values():
            cap = vram_cap(decoder)
            free, total = torch.cuda.mem_get_info()
            torch.cuda.set_per_process_memory_fraction(min(cap, free * 0.95) / total)
            reader = Reader("cuda", decoder)
            before = reader.fingerprint()
            report["decoder_sha256"][decoder] = before
            for dataset in args.datasets.split(","):
                is_binding = dataset == "binding"
                rows = (
                    examples("test", 256, 17021)
                    if is_binding
                    else list(passages(reader.tokenizer, 7, int(dataset.split("-")[1])))
                )
                for thinking in (False, True):
                    reader.thinking = thinking
                    for arm in (
                        ("empty", "text")
                        if is_binding
                        else ("empty", "text", "selective-300", "selective-1000")
                    ):
                        items = []
                        torch.cuda.reset_peak_memory_stats()
                        for row in rows:
                            torch.cuda.synchronize()
                            start = time.perf_counter()
                            evidence = (
                                selective_text(
                                    row, reader.tokenizer, int(arm.split("-")[1])
                                )
                                if arm.startswith("selective-")
                                else row["statement"]
                            )
                            (gen,) = reader.generate(
                                [dict(row, statement=evidence)],
                                "empty" if arm == "empty" else "text",
                            )
                            torch.cuda.synchronize()
                            elapsed = time.perf_counter() - start
                            score = score_answer(
                                gen["completion"], row["answer"], thinking
                            )
                            item = dict(
                                decoder=decoder,
                                dataset=dataset,
                                thinking=thinking,
                                arm=arm,
                                item=row["item"],
                                swapped=row.get("swapped"),
                                **gen,
                                **score,
                                error=failure_category(row, score),
                                seconds=elapsed,
                                gold=row["answer"],
                            )
                            if arm.startswith("selective-"):
                                item["retrieval_tokens"] = len(
                                    reader.tokenizer.encode(
                                        evidence, add_special_tokens=False
                                    )
                                )
                                item["support_recall"] = float(
                                    np.mean(
                                        [
                                            row["sentences"][j] in evidence
                                            for j in row["evidence"]
                                        ]
                                    )
                                )
                            file.write(json.dumps(item) + "\n")
                            budget.advance()
                            items.append(item)
                        peak = torch.cuda.max_memory_reserved()
                        if peak > cap:
                            raise RuntimeError(
                                "Gate 0B exceeded the decoder memory limit"
                            )
                        report["cells"].append(
                            dict(
                                decoder=decoder,
                                dataset=dataset,
                                arm=arm,
                                thinking=thinking,
                                n=len(items),
                                peak_reserved_bytes=peak,
                                p95_s=float(
                                    np.quantile([r["seconds"] for r in items], 0.95)
                                ),
                                accuracy=float(
                                    np.mean([r["correct_casefold"] for r in items])
                                ),
                                raw_accuracy=float(
                                    np.mean([r["correct_raw"] for r in items])
                                ),
                                parity_accuracy={
                                    str(p): float(
                                        np.mean(
                                            [
                                                r["correct_casefold"]
                                                for r in items
                                                if r["item"] % 2 == p
                                            ]
                                        )
                                    )
                                    for p in (0, 1)
                                },
                            )
                        )
                        if arm.startswith("selective-"):
                            report["cells"][-1]["support_recall"] = float(
                                np.mean([r["support_recall"] for r in items])
                            )
            if before != reader.fingerprint():
                raise RuntimeError("Decoder changed during text-only inference")
            del reader
            gc.collect()
            torch.cuda.empty_cache()
    report.update(reader_choice(report["cells"], hardware))
    write_json(out, report)
