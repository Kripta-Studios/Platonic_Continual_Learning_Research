"""Phase 4 Experiment A3: PAWS-Wiki Top-5 reranking and Factual/PAWS modern encoder screening."""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub.constants import HF_HUB_CACHE
from torch.nn.functional import normalize
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .alignment import fit
from .geometry import Whitening
from .migration import rank_metrics, retrieved_ids, top_ranks
from .migration_data import corpus_rows, lexical_hits, query_ids
from .models import Encoder
from .protocol import SEEDS
from .reader import checkpoint_identity, write_json
from .stats import paired_interval
from .stream import digest

SNAPSHOTS = {
    "mmarco-minilm": ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "1427fd652930e4ba29e8149678df786c240d8825"),
    "bge-reranker-v2-m3": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
    "bge-m3": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"),
    "qwen3-emb-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    "embeddinggemma-300m": ("google/embeddinggemma-300m", "57c266a740f537b4dc058e1b0cda161fd15afa75"),
}
QWEN3_QUERY_PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
VRAM_LIMIT_BYTES = int(7.5 * 2**30)


def snapshot_path(name: str) -> Path:
    repo, revision = SNAPSHOTS[name]
    cache = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    path = cache / "snapshots" / revision
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Missing offline snapshot for {name}: {path}")
    return path


def rerank_top5(top5_ids: list[int], pair_scores: dict[int, float]) -> list[int]:
    """Deterministically rerank a frozen Top-5 candidate list (tie-break by Stage-1 rank)."""
    if len(top5_ids) != 5 or len(set(top5_ids)) != 5:
        raise ValueError(f"Expected 5 unique candidates, got {top5_ids!r}")
    return [
        cand
        for _, cand in sorted(
            enumerate(top5_ids),
            key=lambda item: (-float(pair_scores[item[1]]), item[0]),
        )
    ]


def evaluate_reranking_records(records: list[dict], score_lookup: dict[tuple[str, str], float]) -> tuple[dict, list[dict]]:
    """Compute Stage-1 vs Stage-2 metrics and exact transition counts without mutating candidates."""
    out_rows = []
    # Shape counters by (split, direction, seed)
    by_dir_seed = defaultdict(list)
    for rec in records:
        top5 = list(rec["top5_ids"])
        q_text = rec["query_text"]
        doc_texts = rec["cand_texts"]
        if len(top5) != 5 or len(set(top5)) != 5 or len(doc_texts) != 5:
            raise ValueError("Invalid Top-5 record")
        cand_scores = {cid: score_lookup[(q_text, dtext)] for cid, dtext in zip(top5, doc_texts, strict=True)}
        reranked = rerank_top5(top5, cand_scores)
        gold = rec["gold_id"]
        s1_rank = (top5.index(gold) + 1) if gold in top5 else 0
        s2_rank = (reranked.index(gold) + 1) if gold in reranked else 0
        assert (s1_rank > 0) == (s2_rank > 0), "Reranking must preserve Top-5 set & R@5"
        if s1_rank == 0:
            transition = "unreachable"
        elif s1_rank == 1 and s2_rank == 1:
            transition = "kept_hit"
        elif s1_rank > 1 and s2_rank == 1:
            transition = "rescued"
        elif s1_rank == 1 and s2_rank > 1:
            transition = "degraded"
        else:
            transition = "still_miss_in_top5"
        enriched = {
            "corpus": rec["corpus"],
            "reranker": rec["reranker"],
            "source": rec["source"],
            "target": rec["target"],
            "seed": rec["seed"],
            "q_idx": rec["q_idx"],
            "split": rec["split"],
            "gold_id": gold,
            "stage1_top5_ids": top5,
            "stage2_top5_ids": reranked,
            "stage1_rank": s1_rank,
            "stage2_rank": s2_rank,
            "transition": transition,
        }
        out_rows.append(enriched)
        by_dir_seed[(rec["split"], rec["source"], rec["target"], rec["seed"])].append(enriched)

    grouped = defaultdict(list)
    for (split, src, dst, seed), items in by_dir_seed.items():
        items_sorted = sorted(items, key=lambda x: x["q_idx"])
        grouped[(split, src, dst)].append((seed, items_sorted))

    summary = {}
    for (split, src, dst), seed_lists in sorted(grouped.items()):
        seed_lists.sort(key=lambda x: x[0])
        s1_r1_mat = np.array([[int(it["stage1_rank"] == 1) for it in items] for _, items in seed_lists]).T
        s2_r1_mat = np.array([[int(it["stage2_rank"] == 1) for it in items] for _, items in seed_lists]).T
        s1_r5_mat = np.array([[int(0 < it["stage1_rank"] <= 5) for it in items] for _, items in seed_lists]).T
        s2_r5_mat = np.array([[int(0 < it["stage2_rank"] <= 5) for it in items] for _, items in seed_lists]).T
        if not np.array_equal(s1_r5_mat, s2_r5_mat):
            raise AssertionError("Stage-2 R@5 diverged from Stage-1 R@5")
        s1_mrr5 = np.mean([1.0 / it["stage1_rank"] if it["stage1_rank"] > 0 else 0.0 for _, items in seed_lists for it in items])
        s2_mrr5 = np.mean([1.0 / it["stage2_rank"] if it["stage2_rank"] > 0 else 0.0 for _, items in seed_lists for it in items])
        counts = Counter(it["transition"] for _, items in seed_lists for it in items)
        misses_in_top5 = counts["rescued"] + counts["still_miss_in_top5"]
        key = f"{src}->{dst}/{split}"
        summary[key] = {
            "queries_per_seed": len(seed_lists[0][1]),
            "seeds": [s for s, _ in seed_lists],
            "total_evals": sum(counts.values()),
            "stage1_r1": float(s1_r1_mat.mean()),
            "stage2_r1": float(s2_r1_mat.mean()),
            "stage1_r5": float(s1_r5_mat.mean()),
            "stage2_r5": float(s2_r5_mat.mean()),
            "stage1_mrr5": float(s1_mrr5),
            "stage2_mrr5": float(s2_mrr5),
            "delta_r1_paired": paired_interval(s2_r1_mat, s1_r1_mat),
            "transitions": dict(counts),
            "misses_with_gold_in_top5": misses_in_top5,
            "rescue_rate": float(counts["rescued"] / misses_in_top5) if misses_in_top5 else 0.0,
            "degradation_rate": float(counts["degraded"] / max(1, counts["kept_hit"] + counts["degraded"])),
            "net_rescued": int(counts["rescued"] - counts["degraded"]),
        }
    return summary, out_rows


@torch.inference_mode()
def score_cross_encoder_pairs(name: str, pairs_list: list[tuple[str, str]]) -> tuple[dict[tuple[str, str], float], dict]:
    """Score deduplicated (query, doc) pairs offline with strict tokenizer validation and VRAM check."""
    snap = snapshot_path(name)
    if name == "mmarco-minilm":
        tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        assert len(tok) > 1000, f"Unexpected mmarco tokenizer size {len(tok)}"
        tok_id = f"{SNAPSHOTS[name][0]}@{SNAPSHOTS[name][1]}"
        dtype = torch.float16
        batch_size = 128
    elif name == "bge-reranker-v2-m3":
        tok_snap = snapshot_path("bge-m3")
        tok = AutoTokenizer.from_pretrained(tok_snap, local_files_only=True)
        assert len(tok) == 250002, f"Expected BGE-M3 vocab 250002, got {len(tok)}"
        tok_id = f"{SNAPSHOTS['bge-m3'][0]}@{SNAPSHOTS['bge-m3'][1]}"
        dtype = torch.bfloat16
        batch_size = 64
    else:
        raise ValueError(f"Unsupported cross-encoder {name}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForSequenceClassification.from_pretrained(
        snap, local_files_only=True, dtype=dtype
    ).to("cuda").eval().requires_grad_(False)

    # Warmup small batch for latency measurement
    if pairs_list:
        warm = tok(pairs_list[:min(8, len(pairs_list))], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        _ = model(**warm)
        torch.cuda.synchronize()

    started = time.perf_counter()
    scores_list = []
    start = 0
    cur_bs = batch_size
    while start < len(pairs_list):
        chunk = pairs_list[start:start + cur_bs]
        try:
            inp = tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            logits = model(**inp).logits.squeeze(-1).float().cpu().tolist()
            if isinstance(logits, float):
                logits = [logits]
            scores_list.extend(logits)
            start += len(chunk)
        except torch.cuda.OutOfMemoryError:
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            torch.cuda.empty_cache()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak_bytes = int(torch.cuda.max_memory_reserved())
    if peak_bytes > VRAM_LIMIT_BYTES:
        raise RuntimeError(f"{name} exceeded VRAM cap: {peak_bytes / 2**30:.2f} GiB")

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    lookup = dict(zip(pairs_list, scores_list, strict=True))
    meta = {
        "repo": SNAPSHOTS[name][0],
        "snapshot": SNAPSHOTS[name][1],
        "tokenizer_snapshot": tok_id,
        "unique_pairs_scored": len(pairs_list),
        "warm_elapsed_s": float(elapsed),
        "ms_per_pair": float(1000.0 * elapsed / max(1, len(pairs_list))),
        "ms_per_5cand_query": float(5000.0 * elapsed / max(1, len(pairs_list))),
        "peak_reserved_bytes": peak_bytes,
    }
    return lookup, meta


def _paws_rerank_section(paws_docs: list[str], paws_queries: list[str], ids: list[int]) -> tuple[dict, list[dict]]:
    log_path = Path("results/phase3/paws/migration-paired.jsonl.gz")
    if not log_path.is_file():
        raise FileNotFoundError(f"Missing Phase-3 log: {log_path}")

    raw_records = []
    native_seen = set()
    with gzip.open(log_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if (
                row.get("anchors") == 300
                and row.get("method") == "zero_prior_ridge"
                and row.get("metric") == "csls"
                and (row["source"], row["target"]) in (("mpnet", "minilm"), ("minilm", "mpnet"))
            ):
                src, dst, seed = row["source"], row["target"], row["seed"]
                for q_idx, (gold_id, top10) in enumerate(zip(row["ids"], row["top10_ids"], strict=True)):
                    assert gold_id == ids[q_idx]
                    top5 = top10[:5]
                    raw_records.append({
                        "corpus": "paws",
                        "source": src,
                        "target": dst,
                        "seed": seed,
                        "q_idx": q_idx,
                        "split": "pre_change" if q_idx < 512 else "post_change",
                        "gold_id": gold_id,
                        "top5_ids": top5,
                        "query_text": paws_queries[q_idx],
                        "cand_texts": [paws_docs[1024 + cid] for cid in top5],
                    })
                if (dst, seed) not in native_seen:
                    native_seen.add((dst, seed))
                    for q_idx, (gold_id, top10) in enumerate(zip(row["ids"], row["native_top10_ids"], strict=True)):
                        top5 = top10[:5]
                        raw_records.append({
                            "corpus": "paws",
                            "source": f"native-{dst}",
                            "target": dst,
                            "seed": seed,
                            "q_idx": q_idx,
                            "split": "pre_change" if q_idx < 512 else "post_change",
                            "gold_id": gold_id,
                            "top5_ids": top5,
                            "query_text": paws_queries[q_idx],
                            "cand_texts": [paws_docs[1024 + cid] for cid in top5],
                        })

    unique_pairs = list(dict.fromkeys(
        (rec["query_text"], dtext)
        for rec in raw_records
        for dtext in rec["cand_texts"]
    ))
    rerank_summary = {"unique_pairs": len(unique_pairs), "models": {}}
    all_out_rows = []
    for reranker in ("mmarco-minilm", "bge-reranker-v2-m3"):
        lookup, meta = score_cross_encoder_pairs(reranker, unique_pairs)
        tagged = [dict(r, reranker=reranker) for r in raw_records]
        stats, rows_out = evaluate_reranking_records(tagged, lookup)
        rerank_summary["models"][reranker] = {"meta": meta, "results": stats}
        all_out_rows.extend(rows_out)
    return rerank_summary, all_out_rows


@torch.inference_mode()
def encode_modern(name: str, texts: list[str], batch_size: int = 64) -> tuple[torch.Tensor, dict]:
    """Encode texts with locally cached modern embedding model."""
    snap = snapshot_path(name)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    if name == "qwen3-emb-0.6b":
        tok.padding_side = "left"
        eos = tok.eos_token or ""
        prepared = [t if (not eos or t.endswith(eos)) else t + eos for t in texts]
    elif name == "bge-m3":
        prepared = texts
    else:
        raise ValueError(f"Unsupported modern encoder {name}")

    model = AutoModel.from_pretrained(snap, local_files_only=True, dtype=torch.bfloat16).to("cuda").eval().requires_grad_(False)
    vecs = []
    started = time.perf_counter()
    start = 0
    cur_bs = batch_size
    while start < len(prepared):
        chunk = prepared[start:start + cur_bs]
        try:
            inp = tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            hidden = model(**inp).last_hidden_state
            pooled = hidden[:, 0] if name == "bge-m3" else hidden[:, -1]
            normed = normalize(pooled.float(), dim=-1).cpu()
            if not torch.isfinite(normed).all():
                raise ValueError(f"Non-finite embeddings produced by {name}")
            vecs.append(normed)
            start += len(chunk)
        except torch.cuda.OutOfMemoryError:
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            torch.cuda.empty_cache()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak_bytes = int(torch.cuda.max_memory_reserved())
    if peak_bytes > VRAM_LIMIT_BYTES:
        raise RuntimeError(f"{name} encoding exceeded VRAM cap: {peak_bytes / 2**30:.2f} GiB")
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cat(vecs, dim=0), {
        "repo": SNAPSHOTS[name][0],
        "snapshot": SNAPSHOTS[name][1],
        "count": len(texts),
        "dim": int(vecs[0].shape[1]),
        "elapsed_s": float(elapsed),
        "peak_reserved_bytes": peak_bytes,
    }


def _load_or_encode_corpus(corpus: str, docs: tuple[str, ...], query_text: list[str], emb_dir: Path) -> tuple[dict[str, torch.Tensor], dict]:
    all_texts = list(docs) + query_text
    arms = {}
    meta = {}
    phase3_cache = Path("runs/phase3-migration")

    for arm in ("mpnet", "minilm"):
        key = digest([docs, query_text, checkpoint_identity(arm)])
        p3_path = phase3_cache / f"{arm}-{key}.pt"
        p4_path = emb_dir / f"{corpus}-{arm}-{key}.pt"
        if p3_path.is_file():
            arms[arm] = torch.load(p3_path, weights_only=True, map_location="cpu")
            meta[arm] = {"source_cache": str(p3_path), "dim": int(arms[arm].shape[1])}
        elif p4_path.is_file():
            arms[arm] = torch.load(p4_path, weights_only=True, map_location="cpu")
            meta[arm] = {"source_cache": str(p4_path), "dim": int(arms[arm].shape[1])}
        else:
            enc = Encoder(arm, max_length=512)
            arms[arm] = enc.encode(all_texts, batch_size=64)
            del enc
            gc.collect()
            torch.cuda.empty_cache()
            torch.save(arms[arm], p4_path)
            meta[arm] = {"source_cache": str(p4_path), "dim": int(arms[arm].shape[1])}

    text_digest = hashlib.sha256(json.dumps(all_texts, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    for arm in ("bge-m3", "qwen3-emb-0.6b"):
        snap_hash = SNAPSHOTS[arm][1][:12]
        p4_path = emb_dir / f"{corpus}-{arm}-{snap_hash}-{text_digest}.pt"
        if p4_path.is_file():
            arms[arm] = torch.load(p4_path, weights_only=True, map_location="cpu")
            meta[arm] = {"repo": SNAPSHOTS[arm][0], "snapshot": SNAPSHOTS[arm][1], "source_cache": str(p4_path), "dim": int(arms[arm].shape[1])}
        else:
            vec, m = encode_modern(arm, all_texts, batch_size=64)
            torch.save(vec, p4_path)
            arms[arm] = vec
            meta[arm] = {**m, "source_cache": str(p4_path)}

    # Prompted Qwen3 queries reuse the frozen document vectors ([:11024])
    q_prompted = [QWEN3_QUERY_PROMPT + q for q in query_text]
    q_digest = hashlib.sha256(json.dumps(q_prompted, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    q_path = emb_dir / f"{corpus}-qwen3-emb-0.6b-prompted-q-{SNAPSHOTS['qwen3-emb-0.6b'][1][:12]}-{q_digest}.pt"
    if q_path.is_file():
        q_vecs = torch.load(q_path, weights_only=True, map_location="cpu")
        q_meta = {"source_cache": str(q_path), "dim": int(q_vecs.shape[1]), "query_prompt": QWEN3_QUERY_PROMPT}
    else:
        q_vecs, q_meta = encode_modern("qwen3-emb-0.6b", q_prompted, batch_size=64)
        torch.save(q_vecs, q_path)
        q_meta["source_cache"] = str(q_path)
        q_meta["query_prompt"] = QWEN3_QUERY_PROMPT
    arms["qwen3-emb-0.6b-prompted"] = torch.cat((arms["qwen3-emb-0.6b"][:11024], q_vecs), dim=0)
    meta["qwen3-emb-0.6b-prompted"] = q_meta
    return arms, meta


def native_screening(arms: dict[str, torch.Tensor], ids: torch.Tensor) -> dict:
    """Evaluate native retrieval accuracy across all encoders plus a PCA-384 control on the best encoder."""
    results = {}
    for name, vecs in arms.items():
        y = vecs[:1024]
        bank = normalize(vecs[1024:11024].float())
        q = normalize(vecs[11024:].float())
        sim = q @ bank.T
        cos_ranks = top_ranks(sim, ids, historical=False).numpy()
        csls_pre, csls_post = [], []
        for seed in SEEDS:
            perm = torch.randperm(1024, generator=torch.Generator().manual_seed(seed))
            density = (bank @ normalize(y[perm[512:]].float()).T).topk(10).values.mean(1)
            ranks = top_ranks(2 * sim - density, ids, historical=False).numpy()
            csls_pre.append(ranks[:512])
            csls_post.append(ranks[512:])
        results[name] = {
            "dim": int(vecs.shape[1]),
            "cosine": {"pre_change": rank_metrics(cos_ranks[:512]), "post_change": rank_metrics(cos_ranks[512:])},
            "csls": {"pre_change": rank_metrics(np.stack(csls_pre, axis=1)), "post_change": rank_metrics(np.stack(csls_post, axis=1))},
        }
    return results


def add_pca384_control(vecs: torch.Tensor, dim: int = 384) -> torch.Tensor:
    """Fit PCA-384 strictly on calibration indices [:1024] without test leakage."""
    if vecs.shape[1] <= dim:
        raise ValueError(f"Cannot project {vecs.shape[1]}D to {dim}D")
    pca = Whitening.fit(vecs[:1024], dim, 0.1, adaptive=False)
    return normalize(((vecs.double() - pca.center) @ pca.axes).float(), dim=-1)


def cross_family_migration(
    arms: dict[str, torch.Tensor],
    directions: list[tuple[str, str]],
    ids: torch.Tensor,
    docs: tuple[str, ...],
    query_text: list[str],
    anchors_list: tuple[int, ...] = (50, 300),
    rerank_best: bool = False,
) -> tuple[list[dict], dict | None]:
    cells = []
    best_pair = None
    best_r5 = -1.0
    best_top5_by_seed = None

    for src, dst in directions:
        x, y = arms[src][:1024], arms[dst][:1024]
        oldbank = normalize(arms[dst][1024:11024].float())
        oldquery = arms[dst][11024:]
        newquery = arms[src][11024:]
        native_scores = normalize(oldquery.float()) @ oldbank.T

        native_ranks = {"cosine": [], "csls": []}
        accum = {}
        top5_capture = {}
        for seed in SEEDS:
            perm = torch.randperm(1024, generator=torch.Generator().manual_seed(seed))
            native_density = (oldbank @ normalize(y[perm[512:]].float()).T).topk(10).values.mean(1)
            native_ranks["cosine"].append(top_ranks(native_scores, ids, historical=False).numpy())
            native_ranks["csls"].append(top_ranks(2 * native_scores - native_density, ids, historical=False).numpy())

            for n in anchors_list:
                mapping = fit(x[perm[:n]], y[perm[:n]])
                bank = torch.cat((oldbank[:9744], normalize(mapping(arms[src][10768:11024]).float())))
                mapped = mapping(newquery)
                support = normalize(mapping(x[perm[512:]]).float())
                similarity = normalize(mapped.float()) @ bank.T
                correction = (bank @ support.T).topk(10).values.mean(1)
                for metric, score in (("cosine", similarity), ("csls", 2 * similarity - correction)):
                    ranks = top_ranks(score, ids, historical=False).numpy()
                    accum.setdefault((n, metric), []).append(ranks)
                    if rerank_best and n == 300 and metric == "csls":
                        top5_capture[seed] = retrieved_ids(score)[:, :5].tolist()

        for (n, metric), samples in accum.items():
            ranks_mat = np.stack(samples, axis=1)
            nat_mat = np.stack(native_ranks[metric], axis=1)
            r5_val = rank_metrics(ranks_mat[:512])["r5"]
            cell = {
                "source": src,
                "target": dst,
                "anchors": n,
                "method": "zero_prior_ridge",
                "metric": metric,
                "pre_change": rank_metrics(ranks_mat[:512]),
                "post_change": rank_metrics(ranks_mat[512:]),
                "native_pre_change": rank_metrics(nat_mat[:512]),
                "paired_native_r5": paired_interval(((ranks_mat[:512] > 0) & (ranks_mat[:512] <= 5)), ((nat_mat[:512] > 0) & (nat_mat[:512] <= 5))),
            }
            cells.append(cell)
            if rerank_best and n == 300 and metric == "csls" and "pca" not in (src, dst) and "prompted" not in src and "prompted" not in dst:
                if r5_val > best_r5:
                    best_r5 = r5_val
                    best_pair = (src, dst)
                    best_top5_by_seed = top5_capture

    rerank_result = None
    if rerank_best and best_pair is not None and best_r5 >= 0.50:
        src, dst = best_pair
        ids_list = ids.tolist()
        recs = []
        for seed in SEEDS:
            for q_idx, (gold_id, top5) in enumerate(zip(ids_list, best_top5_by_seed[seed], strict=True)):
                recs.append({
                    "corpus": "factual",
                    "reranker": "bge-reranker-v2-m3",
                    "source": src,
                    "target": dst,
                    "seed": seed,
                    "q_idx": q_idx,
                    "split": "pre_change" if q_idx < 512 else "post_change",
                    "gold_id": gold_id,
                    "top5_ids": top5,
                    "query_text": query_text[q_idx],
                    "cand_texts": [docs[1024 + cid] for cid in top5],
                })
        pairs_to_score = list(dict.fromkeys((r["query_text"], d) for r in recs for d in r["cand_texts"]))
        lookup, meta = score_cross_encoder_pairs("bge-reranker-v2-m3", pairs_to_score)
        stats, _ = evaluate_reranking_records(recs, lookup)
        rerank_result = {"pair": f"{src}->{dst}", "stage1_r5": best_r5, "meta": meta, "results": stats}
    return cells, rerank_result


def run_a3(out_dir: Path, emb_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_dir.mkdir(parents=True, exist_ok=True)
    ids = query_ids()
    ids_list = ids.tolist()

    # Load PAWS corpus for A3.1 + A3.2
    paws_rows = corpus_rows("paws")
    paws_docs, paws_all_q = zip(*paws_rows)
    paws_queries = [paws_all_q[1024 + i] for i in ids_list]

    print("Running A3.1: PAWS-Wiki frozen Top-5 cross-encoder reranking...", flush=True)
    paws_rerank, paws_rerank_rows = _paws_rerank_section(list(paws_docs), paws_queries, ids_list)
    with gzip.open(out_dir / "a3_paws_rerank_paired.jsonl.gz", "wt", encoding="utf-8") as f:
        for row in paws_rerank_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    corpora_report = {}
    for corpus in ("factual", "paws"):
        print(f"Running A3.2 on {corpus}...", flush=True)
        rows = paws_rows if corpus == "paws" else corpus_rows("factual")
        docs, all_q = zip(*rows)
        q_text = [all_q[1024 + i] for i in ids_list]
        lexical = float(lexical_hits(docs[1024:], q_text, ids.numpy()).mean())
        arms, meta = _load_or_encode_corpus(corpus, docs, q_text, emb_dir)
        native = native_screening(arms, ids)

        # PCA-384 control on the best non-prompted encoder with dim > 384
        best_base = max(
            (k for k in ("bge-m3", "qwen3-emb-0.6b", "mpnet") if arms[k].shape[1] > 384),
            key=lambda k: native[k]["csls"]["pre_change"]["r1"],
        )
        pca_name = f"{best_base}-pca384"
        arms[pca_name] = add_pca384_control(arms[best_base], 384)
        native[pca_name] = native_screening({pca_name: arms[pca_name]}, ids)[pca_name]

        # Select qualifying directions
        if corpus == "factual":
            qualifiers = [
                k for k in ("mpnet", "minilm", "bge-m3", "qwen3-emb-0.6b")
                if native[k]["csls"]["pre_change"]["r5"] >= 0.50
            ]
            directions = [(s, d) for s in qualifiers for d in qualifiers if s != d]
            if best_base in qualifiers:
                directions.extend([(best_base, pca_name), (pca_name, best_base)])
        else:
            qualifiers = ["mpnet", "minilm", "bge-m3", "qwen3-emb-0.6b"]
            directions = [(s, d) for s in qualifiers for d in qualifiers if s != d]
            directions.extend([
                ("bge-m3", "qwen3-emb-0.6b-prompted"),
                ("qwen3-emb-0.6b-prompted", "bge-m3"),
                (best_base, pca_name),
                (pca_name, best_base),
            ])

        mig_cells, rerank_best_factual = cross_family_migration(
            arms, directions, ids, docs, q_text, anchors_list=(50, 300), rerank_best=(corpus == "factual")
        )
        corpora_report[corpus] = {
            "bm25_r10": lexical,
            "encoders_meta": meta,
            "pca384_base": best_base,
            "qualifying_encoders_r5_ge_050": qualifiers if corpus == "factual" else qualifiers,
            "native_screening": native,
            "cross_family_migration": mig_cells,
            "best_migration_rerank": rerank_best_factual,
        }

    report = {
        "experiment": "A3",
        "seeds": list(SEEDS),
        "embeddinggemma-300m": {
            "status": "skipped_missing_local_weights",
            "snapshot": SNAPSHOTS["embeddinggemma-300m"][1],
        },
        "a3_1_paws_rerank": paws_rerank,
        "a3_2_screening_and_migration": corpora_report,
    }
    write_json(out_dir / "a3_migration.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/phase4"))
    parser.add_argument("--emb-dir", type=Path, default=Path("runs/phase4/embeddings"))
    args = parser.parse_args()
    run_a3(args.out, args.emb_dir)


if __name__ == "__main__":
    main()
