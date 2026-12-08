"""Phase 4 Experiment A2: Qwen3-1.7B LongStream thinking budget, formatting, and 2-step diagnostics."""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import time
from collections import Counter
from pathlib import Path

import torch

from . import reader_gate
from .protocol import SEEDS
from .reader import Reader, write_json
from .stream_v2 import world

VRAM_LIMIT_BYTES = int(8.0 * 2**30)
PHASE3_TRACE_PATH = Path("results/phase3/reader0-ep31.jsonl.gz")
FORMAT_DIRECTIVE = "\nReply with ONLY the final location name (no extra words, punctuation, or explanation)."


def decisive_sentences(item_id: int) -> tuple[str, str]:
    """Return the exact decisive (hop1_sentence, hop2_sentence) pair for LongStream world item_id."""
    _, sentences, _ = world(item_id)
    # sentences[3] supersedes sentences[0] for supervisor/team; sentences[4] sets current base.
    return sentences[3], sentences[4]


def audit_retrieval_coverage(rows: list[dict], tokenizer, budgets: tuple[int, ...] = (300, 1000)) -> dict:
    """Audit exact presence of decisive hop-1 and hop-2 sentences across full and selective texts."""
    report = {}
    full_h1 = full_h2 = full_both = 0
    per_item_full = {}
    for row in rows:
        h1, h2 = decisive_sentences(row["item"])
        has1 = h1 in row["statement"]
        has2 = h2 in row["statement"]
        both = has1 and has2
        full_h1 += int(has1)
        full_h2 += int(has2)
        full_both += int(both)
        per_item_full[row["item"]] = (has1, has2, both)
    n = max(1, len(rows))
    report["text"] = {
        "n": len(rows),
        "hop1_present": full_h1,
        "hop2_present": full_h2,
        "both_decisive": full_both,
        "both_rate": full_both / n,
    }
    for budget in budgets:
        b_h1 = b_h2 = b_both = 0
        sel_map = {}
        for row in rows:
            h1, h2 = decisive_sentences(row["item"])
            sel = reader_gate.selective_text(row, tokenizer, budget)
            has1 = h1 in sel
            has2 = h2 in sel
            both = has1 and has2
            b_h1 += int(has1)
            b_h2 += int(has2)
            b_both += int(both)
            sel_map[row["item"]] = (has1, has2, both, sel)
        report[f"selective-{budget}"] = {
            "n": len(rows),
            "hop1_present": b_h1,
            "hop2_present": b_h2,
            "both_decisive": b_both,
            "both_rate": b_both / n,
            "per_item": sel_map,
        }
    report["text"]["per_item"] = per_item_full
    return report


def score_thinking_trace(raw: str, gold: str, thinking: bool, row_meta: dict, generated_ids: list[int], truncated: bool) -> dict:
    """Parse completion, detect closed </think> / gold-in-think leaks, and assign failure category."""
    scored = reader_gate.score_answer(raw, gold, thinking=thinking)
    if thinking:
        before, sep, _ = raw.partition("</think>")
        closed_think = bool(sep)
        gold_in_think = gold.strip().casefold() in before.casefold()
    else:
        closed_think = None
        gold_in_think = False
    return {
        **scored,
        "closed_think": closed_think,
        "truncated": bool(truncated),
        "gold_in_think": gold_in_think,
        "output_tokens": len(generated_ids),
        "error": reader_gate.failure_category(row_meta, scored),
    }


def _phase3_baseline_records(dataset: str, arm: str, thinking: bool) -> dict[int, dict]:
    if not PHASE3_TRACE_PATH.is_file():
        return {}
    out = {}
    with gzip.open(PHASE3_TRACE_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if (
                r.get("decoder") == "qwen17"
                and r.get("dataset") == dataset
                and r.get("arm") == arm
                and r.get("thinking") is thinking
            ):
                out[r["item"]] = r
    return out


def check_prefix_parity(reader: Reader, rows_1024: list[dict], n_items: int = 16) -> dict:
    """Verify bit-for-bit greedy prefix equality up to token 256 against Phase-3 traces."""
    p3 = _phase3_baseline_records("longstream-1024", "text", True)
    if not p3:
        raise FileNotFoundError(f"Missing Phase-3 qwen17 longstream-1024 traces in {PHASE3_TRACE_PATH}")
    prev_thinking = getattr(reader, "thinking", False)
    reader.thinking = True
    try:
        subset = rows_1024[:n_items]
        gens = reader.generate(subset, "text", batch_size=8, max_new_tokens=512)
    finally:
        reader.thinking = prev_thinking

    matches = 0
    mismatches = []
    for row, gen in zip(subset, gens, strict=True):
        ref_ids = p3[row["item"]]["generated_ids"]
        k = min(256, len(ref_ids), len(gen["generated_ids"]))
        new_prefix = gen["generated_ids"][:k]
        ref_prefix = ref_ids[:k]
        if new_prefix == ref_prefix and k == len(ref_ids):
            matches += 1
        else:
            div = next((i for i, (a, b) in enumerate(zip(new_prefix, ref_prefix)) if a != b), k)
            mismatches.append({"item": row["item"], "first_mismatch_pos": div, "ref_len": len(ref_ids)})
    return {
        "n_checked": len(subset),
        "exact_matches": matches,
        "passed": matches == len(subset),
        "mismatches": mismatches[:5],
    }


def _generate_with_oom_fallback(reader: Reader, rows: list[dict], batch_size: int, max_new_tokens: int) -> tuple[list[dict], int]:
    """Run Reader.generate cleanly across chunks with OOM halving and strict VRAM check."""
    out = []
    start = 0
    cur_bs = batch_size
    if getattr(reader, "_decode_graph", None) is not None and reader._decode_graph.batch != cur_bs:
        reader._decode_graph = None
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    while start < len(rows):
        chunk = rows[start:start + cur_bs]
        try:
            gens = reader.generate(chunk, "text", batch_size=cur_bs, max_new_tokens=max_new_tokens)
            out.extend(gens)
            start += len(chunk)
        except torch.cuda.OutOfMemoryError:
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            reader._decode_graph = None
            gc.collect()
            torch.cuda.empty_cache()
            print(f"A2 OOM fallback: shrinking batch_size to {cur_bs}", flush=True)
    peak = int(torch.cuda.max_memory_reserved())
    if peak > VRAM_LIMIT_BYTES:
        raise RuntimeError(f"A2 exceeded 8.0 GiB VRAM cap: {peak / 2**30:.2f} GiB")
    return out, peak


def _summarize_cell(cell_name: str, items: list[dict], elapsed_s: float, peak_bytes: int, extra: dict | None = None) -> dict:
    n = max(1, len(items))
    closed = [it for it in items if it["closed_think"]]
    with_both = [it for it in items if it.get("has_both_decisive")]
    without_both = [it for it in items if not it.get("has_both_decisive")]
    summary = {
        "cell": cell_name,
        "n": len(items),
        "elapsed_s": float(elapsed_s),
        "peak_reserved_bytes": int(peak_bytes),
        "raw_accuracy": sum(it["correct_raw"] for it in items) / n,
        "accuracy_casefold": sum(it["correct_casefold"] for it in items) / n,
        "closed_think_count": sum(bool(it["closed_think"]) for it in items),
        "closed_think_rate": sum(bool(it["closed_think"]) for it in items) / n,
        "accuracy_among_closed_think": (sum(it["correct_casefold"] for it in closed) / len(closed)) if closed else 0.0,
        "gold_in_think_count": sum(bool(it["gold_in_think"]) for it in items),
        "truncated_count": sum(bool(it["truncated"]) for it in items),
        "mean_output_tokens": float(sum(it["output_tokens"] for it in items) / n),
        "both_decisive_count": len(with_both),
        "accuracy_when_both_decisive": (sum(it["correct_casefold"] for it in with_both) / len(with_both)) if with_both else 0.0,
        "accuracy_when_missing_decisive": (sum(it["correct_casefold"] for it in without_both) / len(without_both)) if without_both else 0.0,
        "errors": dict(Counter(it["error"] for it in items)),
    }
    if extra:
        summary.update(extra)
    return summary


def _transition_stats(baseline_items: list[dict], new_items: list[dict]) -> dict:
    b_map = {it["item"]: it["correct_casefold"] for it in baseline_items}
    counts = Counter()
    for it in new_items:
        prev = bool(b_map.get(it["item"], False))
        cur = bool(it["correct_casefold"])
        counts[(prev, cur)] += 1
    return {
        "n_paired": len(new_items),
        "wrong_to_correct": counts[(False, True)],
        "correct_to_wrong": counts[(True, False)],
        "stayed_correct": counts[(True, True)],
        "stayed_wrong": counts[(False, False)],
    }


def _evaluate_standard_cell(
    reader: Reader,
    subset_rows: list[dict],
    audit_info: dict,
    *,
    dataset: str,
    arm: str,
    thinking: bool,
    max_new_tokens: int,
    format_strict: bool,
    batch_size: int,
    trace_file,
) -> tuple[dict, list[dict]]:
    cell_name = f"{dataset}|{arm}|think={thinking}|max={max_new_tokens}|fmt={'strict' if format_strict else 'orig'}"
    print(f"Running A2 cell ({len(subset_rows)} items): {cell_name}", flush=True)
    reader.thinking = thinking
    reader.parts_cache.clear()

    prompts = []
    coverage = {}
    for row in subset_rows:
        item_id = row["item"]
        if arm == "text":
            has1, has2, both = audit_info["text"]["per_item"][item_id]
            stmt = row["statement"]
        else:
            has1, has2, both, stmt = audit_info[arm]["per_item"][item_id]
        coverage[item_id] = (has1, has2, both)
        q = row["question"] + (FORMAT_DIRECTIVE if format_strict else "")
        prompts.append(dict(row, statement=stmt, question=q))

    t0 = time.perf_counter()
    gens, peak = _generate_with_oom_fallback(reader, prompts, batch_size, max_new_tokens)
    elapsed = time.perf_counter() - t0

    items = []
    for row, gen in zip(subset_rows, gens, strict=True):
        has1, has2, both = coverage[row["item"]]
        scored = score_thinking_trace(gen["completion"], row["answer"], thinking, row, gen["generated_ids"], gen["truncated"])
        rec = {
            "cell": cell_name,
            "dataset": dataset,
            "arm": arm,
            "thinking": thinking,
            "max_new_tokens": max_new_tokens,
            "format_strict": format_strict,
            "item": row["item"],
            "gold": row["answer"],
            "has_hop1_sentence": has1,
            "has_hop2_sentence": has2,
            "has_both_decisive": both,
            **scored,
            "completion": gen["completion"],
        }
        items.append(rec)
        trace_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
    trace_file.flush()

    summary = _summarize_cell(cell_name, items, elapsed, peak, {
        "dataset": dataset,
        "arm": arm,
        "thinking": thinking,
        "max_new_tokens": max_new_tokens,
        "format_strict": format_strict,
    })
    print(f"  -> {cell_name} [n={len(items)}]: acc={summary['accuracy_casefold']:.4f}, closed={summary['closed_think_count']}/{summary['n']}, mean_tok={summary['mean_output_tokens']:.1f}, time={elapsed:.1f}s", flush=True)
    return summary, items


def _evaluate_decomposition(
    reader: Reader,
    subset_rows: list[dict],
    *,
    dataset: str,
    thinking: bool,
    max_new_tokens: int,
    batch_size: int,
    trace_file,
) -> list[dict]:
    reader.thinking = thinking
    summaries = []

    reader.parts_cache.clear()
    hop1_rows = []
    for row in subset_rows:
        alias = next(iter(world(row["item"])[0].keys()))
        hop1_rows.append(dict(
            row,
            question=f"Which team or person currently supervises {alias}? Reply with ONLY the name.",
            answer=row["first_hop"],
        ))
    t0 = time.perf_counter()
    g1, pk1 = _generate_with_oom_fallback(reader, hop1_rows, batch_size, max_new_tokens)
    e1 = time.perf_counter() - t0
    hop1_items = []
    pred_teams = {}
    for row, hrow, gen in zip(subset_rows, hop1_rows, g1, strict=True):
        scored = score_thinking_trace(gen["completion"], hrow["answer"], thinking, hrow, gen["generated_ids"], gen["truncated"])
        pred_teams[row["item"]] = scored["prediction"]
        rec = {
            "cell": f"{dataset}|decomp_hop1|think={thinking}",
            "dataset": dataset,
            "arm": "text",
            "thinking": thinking,
            "max_new_tokens": max_new_tokens,
            "item": row["item"],
            "gold": hrow["answer"],
            "has_hop1_sentence": True,
            "has_hop2_sentence": True,
            "has_both_decisive": True,
            **scored,
        }
        hop1_items.append(rec)
        trace_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
    s1 = _summarize_cell(f"{dataset}|decomp_hop1|think={thinking}", hop1_items, e1, pk1)
    summaries.append(s1)
    print(f"  -> {s1['cell']} [n={len(subset_rows)}]: hop1_acc={s1['accuracy_casefold']:.4f}, time={e1:.1f}s", flush=True)

    for mode in ("hop2_pred", "hop2_gold"):
        reader.parts_cache.clear()
        h2_rows = []
        for row in subset_rows:
            team = pred_teams[row["item"]] if mode == "hop2_pred" else row["first_hop"]
            if not team:
                team = "unknown"
            h2_rows.append(dict(row, question=f"Where is {team} currently based? Reply with ONLY the location name."))
        t0 = time.perf_counter()
        g2, pk2 = _generate_with_oom_fallback(reader, h2_rows, batch_size, max_new_tokens)
        e2 = time.perf_counter() - t0
        h2_items = []
        for row, gen in zip(subset_rows, g2, strict=True):
            scored = score_thinking_trace(gen["completion"], row["answer"], thinking, row, gen["generated_ids"], gen["truncated"])
            rec = {
                "cell": f"{dataset}|decomp_{mode}|think={thinking}",
                "dataset": dataset,
                "arm": "text",
                "thinking": thinking,
                "max_new_tokens": max_new_tokens,
                "item": row["item"],
                "gold": row["answer"],
                "has_hop1_sentence": True,
                "has_hop2_sentence": True,
                "has_both_decisive": True,
                **scored,
            }
            h2_items.append(rec)
            trace_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
        s2 = _summarize_cell(f"{dataset}|decomp_{mode}|think={thinking}", h2_items, e2, pk2)
        summaries.append(s2)
        print(f"  -> {s2['cell']} [n={len(subset_rows)}]: acc={s2['accuracy_casefold']:.4f}, time={e2:.1f}s", flush=True)

    trace_file.flush()
    return summaries


def _evaluate_oracle_2sent(reader: Reader, rows: list[dict], *, dataset: str, thinking: bool, max_new_tokens: int, batch_size: int, trace_file) -> dict:
    reader.thinking = thinking
    reader.parts_cache.clear()
    oracle_rows = []
    for row in rows:
        h1, h2 = decisive_sentences(row["item"])
        oracle_rows.append(dict(row, statement=f"{h1} {h2}", question=row["question"] + FORMAT_DIRECTIVE))
    t0 = time.perf_counter()
    go, pko = _generate_with_oom_fallback(reader, oracle_rows, batch_size, max_new_tokens)
    eo = time.perf_counter() - t0
    items = []
    for row, gen in zip(rows, go, strict=True):
        scored = score_thinking_trace(gen["completion"], row["answer"], thinking, row, gen["generated_ids"], gen["truncated"])
        rec = {
            "cell": f"{dataset}|oracle_2sent|think={thinking}",
            "dataset": dataset,
            "arm": "oracle_2sent",
            "thinking": thinking,
            "max_new_tokens": max_new_tokens,
            "item": row["item"],
            "gold": row["answer"],
            "has_hop1_sentence": True,
            "has_hop2_sentence": True,
            "has_both_decisive": True,
            **scored,
        }
        items.append(rec)
        trace_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
    trace_file.flush()
    so = _summarize_cell(f"{dataset}|oracle_2sent|think={thinking}", items, eo, pko)
    print(f"  -> {so['cell']} [n={len(items)}]: acc={so['accuracy_casefold']:.4f}, closed={so['closed_think_count']}/{so['n']}, time={eo:.1f}s", flush=True)
    return so


def _save_report(out_dir: Path, decoder_sha256: str, total_started: float, parity: dict, clean_audit: dict, cells_summary: list, decomp_results: list, transitions: dict) -> dict:
    report = {
        "experiment": "A2",
        "decoder": "qwen17",
        "decoder_sha256": decoder_sha256,
        "total_elapsed_s": float(time.perf_counter() - total_started),
        "prefix_parity_16": parity,
        "retrieval_coverage_audit": clean_audit,
        "cells": cells_summary,
        "decomposition_and_oracle": decomp_results,
        "transitions": transitions,
    }
    write_json(out_dir / "a2_icl.json", report)
    return report


def run_a2(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = Reader("cuda", decoder="qwen17")
    decoder_sha256 = reader.fingerprint()
    print(f"Loaded Qwen3-1.7B ({decoder_sha256[:12]})", flush=True)

    rows_by_len = {
        "longstream-1024": list(reader_gate.passages(reader.tokenizer, SEEDS[0], 1024)),
        "longstream-2048": list(reader_gate.passages(reader.tokenizer, SEEDS[0], 2048)),
    }

    audit = {}
    for name, rows in rows_by_len.items():
        info = audit_retrieval_coverage(rows, reader.tokenizer)
        assert info["text"]["both_rate"] == 1.0, f"{name} text must contain 100% decisive pairs"
        audit[name] = info

    clean_audit = {
        ds: {arm: {k: v for k, v in vals.items() if k != "per_item"} for arm, vals in arm_map.items()}
        for ds, arm_map in audit.items()
    }

    parity = check_prefix_parity(reader, rows_by_len["longstream-1024"], n_items=16)
    print(f"Prefix parity check: {parity['exact_matches']}/{parity['n_checked']} exact", flush=True)
    if not parity["passed"]:
        raise RuntimeError(f"Greedy prefix parity failed against Phase-3 traces: {parity}")

    p3_1024_text = list(_phase3_baseline_records("longstream-1024", "text", True).values())
    p3_1024_s1000 = list(_phase3_baseline_records("longstream-1024", "selective-1000", True).values())
    p3_2048_text = list(_phase3_baseline_records("longstream-2048", "text", True).values())

    cells_summary, decomp_results, cells_items, transitions = [], [], {}, {}
    total_started = time.perf_counter()

    with gzip.open(out_dir / "a2_icl_traces.jsonl.gz", "wt", encoding="utf-8") as trace_f:
        # Tier 1: Full N=256 fast runs (direct strict, 2-sentence oracle, direct 2-step)
        for ds, bs in (("longstream-1024", 8), ("longstream-2048", 4)):
            s, items = _evaluate_standard_cell(
                reader, rows_by_len[ds], audit[ds],
                dataset=ds, arm="text", thinking=False, max_new_tokens=32, format_strict=True, batch_size=bs, trace_file=trace_f,
            )
            cells_summary.append(s)
            cells_items[s["cell"]] = items
            _save_report(out_dir, decoder_sha256, total_started, parity, clean_audit, cells_summary, decomp_results, transitions)

        # 2-sentence oracle on full N=256 (identical decisive pair for 1024 & 2048, tag dataset='shared_256')
        for th, mx, bs in ((False, 32, 32), (True, 512, 8)):
            so = _evaluate_oracle_2sent(reader, rows_by_len["longstream-1024"], dataset="shared_256", thinking=th, max_new_tokens=mx, batch_size=bs, trace_file=trace_f)
            decomp_results.append(so)
            _save_report(out_dir, decoder_sha256, total_started, parity, clean_audit, cells_summary, decomp_results, transitions)

        # Direct non-thinking 2-step decomposition on full N=256
        for ds, bs in (("longstream-1024", 8), ("longstream-2048", 4)):
            decomp_results.extend(
                _evaluate_decomposition(reader, rows_by_len[ds], dataset=ds, thinking=False, max_new_tokens=32, batch_size=bs, trace_file=trace_f)
            )
            _save_report(out_dir, decoder_sha256, total_started, parity, clean_audit, cells_summary, decomp_results, transitions)

        # Tier 2: Stratified N=64 diagnostic thinking budget sweep x format rule (ordered by priority)
        thinking_specs = [
            ("longstream-1024", "text", 512, False, 8),
            ("longstream-1024", "text", 1024, False, 8),
            ("longstream-1024", "text", 1024, True, 8),
            ("longstream-1024", "selective-1000", 512, False, 8),
            ("longstream-1024", "selective-1000", 1024, False, 8),
            ("longstream-1024", "selective-300", 512, False, 8),
            ("longstream-2048", "text", 512, False, 4),
            ("longstream-2048", "text", 1024, False, 4),
            ("longstream-2048", "text", 1024, True, 4),
            ("longstream-2048", "selective-1000", 1024, False, 4),
        ]
        for ds, arm, max_new, fmt, bs in thinking_specs:
            if time.perf_counter() - total_started > 1650:
                print("A2 approaching 27.5-min guardrail; halting remaining Tier-2 cells cleanly.", flush=True)
                break
            subset = rows_by_len[ds][:64]
            s, items = _evaluate_standard_cell(
                reader, subset, audit[ds],
                dataset=ds, arm=arm, thinking=True, max_new_tokens=max_new, format_strict=fmt, batch_size=bs, trace_file=trace_f,
            )
            if arm == "text" and s["accuracy_casefold"] >= 0.65:
                print(f"  -> {s['cell']} achieved >=0.65 on N=64; expanding to full N=256!", flush=True)
                s_rest, items_rest = _evaluate_standard_cell(
                    reader, rows_by_len[ds][64:], audit[ds],
                    dataset=ds, arm=arm, thinking=True, max_new_tokens=max_new, format_strict=fmt, batch_size=bs, trace_file=trace_f,
                )
                items.extend(items_rest)
                s = _summarize_cell(s["cell"], items, s["elapsed_s"] + s_rest["elapsed_s"], max(s["peak_reserved_bytes"], s_rest["peak_reserved_bytes"]), {
                    "dataset": ds, "arm": arm, "thinking": True, "max_new_tokens": max_new, "format_strict": fmt,
                })
            cells_summary.append(s)
            cells_items[s["cell"]] = items
            _save_report(out_dir, decoder_sha256, total_started, parity, clean_audit, cells_summary, decomp_results, transitions)

        # Tier 2 Thinking 2-step decomposition (N=64) if within 27.5 min
        for ds, bs in (("longstream-1024", 8), ("longstream-2048", 4)):
            if time.perf_counter() - total_started > 1650:
                break
            decomp_results.extend(
                _evaluate_decomposition(reader, rows_by_len[ds][:64], dataset=ds, thinking=True, max_new_tokens=512, batch_size=bs, trace_file=trace_f)
            )
            _save_report(out_dir, decoder_sha256, total_started, parity, clean_audit, cells_summary, decomp_results, transitions)

    if p3_1024_text and "longstream-1024|text|think=True|max=512|fmt=orig" in cells_items:
        transitions["1024_text_256_to_512"] = _transition_stats(p3_1024_text, cells_items["longstream-1024|text|think=True|max=512|fmt=orig"])
    if p3_1024_text and "longstream-1024|text|think=True|max=1024|fmt=orig" in cells_items:
        transitions["1024_text_256_to_1024"] = _transition_stats(p3_1024_text, cells_items["longstream-1024|text|think=True|max=1024|fmt=orig"])
    if "longstream-1024|text|think=True|max=1024|fmt=orig" in cells_items and "longstream-1024|text|think=True|max=1024|fmt=strict" in cells_items:
        transitions["1024_text_orig1024_to_fmt1024"] = _transition_stats(
            cells_items["longstream-1024|text|think=True|max=1024|fmt=orig"],
            cells_items["longstream-1024|text|think=True|max=1024|fmt=strict"],
        )
    if p3_1024_s1000 and "longstream-1024|selective-1000|think=True|max=1024|fmt=orig" in cells_items:
        transitions["1024_sel1000_256_to_1024"] = _transition_stats(p3_1024_s1000, cells_items["longstream-1024|selective-1000|think=True|max=1024|fmt=orig"])
    if p3_2048_text and "longstream-2048|text|think=True|max=1024|fmt=orig" in cells_items:
        transitions["2048_text_256_to_1024"] = _transition_stats(p3_2048_text, cells_items["longstream-2048|text|think=True|max=1024|fmt=orig"])
    if "longstream-2048|text|think=True|max=1024|fmt=orig" in cells_items and "longstream-2048|text|think=True|max=1024|fmt=strict" in cells_items:
        transitions["2048_text_orig1024_to_fmt1024"] = _transition_stats(
            cells_items["longstream-2048|text|think=True|max=1024|fmt=orig"],
            cells_items["longstream-2048|text|think=True|max=1024|fmt=strict"],
        )

    report = _save_report(out_dir, decoder_sha256, total_started, parity, clean_audit, cells_summary, decomp_results, transitions)

    del reader
    gc.collect()
    torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/phase4"))
    args = parser.parse_args()
    run_a2(args.out)


if __name__ == "__main__":
    main()
