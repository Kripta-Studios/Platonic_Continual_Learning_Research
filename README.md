# Platonic Continual Learning Research

Can a **frozen** small language model (`Qwen3-0.6B` / `Qwen3-1.7B`) reliably read newly written, updated, and retracted exact facts from a compact external **latent vector memory** after thousands of mutations — and can that external memory migrate across encoder upgrades without re-indexing?

This repository implements a versioned bitemporal factual store, lexical and neural retrieval, frozen-LLM latent readers, matched-initialization encoder adaptations, cross-encoder alignment + two-stage reranking, and a **four-phase preregistered empirical campaign** executed offline (`HF_HUB_OFFLINE=1`) with SHA-256 artifact manifests (`results/SHA256SUMS`), paired bootstrap 95% confidence intervals, Holm-Bonferroni corrections, and >180 unit tests.

---

## Summary Across Phases 1–4

| Phase | Scope & Question | Main Verified Finding | Gate / Verdict |
|---|---|---|---|
| **Phase 4 (Block A)** | Two-stage cross-encoder migration (`PAWS-Wiki` + modern encoders), `Qwen3-1.7B` `LongStream` ICL diagnosis, decoupled bitemporal calibration (`G-TEMP-v4`) | Adding `BAAI/bge-reranker-v2-m3` on frozen Top-5 lifted `minilm → mpnet` **45.83% → 84.38% R@1** (+38.54 pp) and `mpnet → minilm` **47.59% → 82.42% R@1** (+34.83 pp), beating un-reranked native encoders (`77.60%`/`80.21%`). `BGE-M3 ↔ Qwen3-Emb-0.6B` linear migration hit **99.3%–99.5% R@5**. `Qwen3-1.7B` scored **100%** (`256/256`) on 2-sentence oracles vs **0/64** on `1024`-tok streams even at `max_new_tokens=1024`. | **A3 positive** (2-stage migration validated); **A2** cleanly isolates distractor collapse; **A1** cleanly failed `G-TEMP-v4` (`G-EXTRACT-v4` blocked) |
| **Phase 3 (Branch D)** | Confirmatory negative-boundary audit across geometry whitening, `LongStream`, `G-MIG-v3`, `G-TEMP-v3`, and `G-SYS-0` (`180` pytest passed, `265/265` SHA-256 locks) | Closed as a high-rigor negative boundary: JEPA whitening test/fit variance ratio `2.152` (`>2.0`), `LongStream` best `1/256`, `n=50` anchor migration collapse (`3.39%` R@1), miscalibrated `G-TEMP-v3`, and `G-SYS-0` oracle/text p95 latency ratio `0.1547` (0.6B) / `0.1176` (1.7B). | **Branch D closed** |
| **Phase 2** | `JEPA → MPNet` color migration, whitening, `n<=50` migration, Q-CAM adapter, KV cache | Color reading after `JEPA → MPNet` migration **passed** (`235, 232, 235 / 256` vs `33/256` permuted control, **+78.52 pp**, 95% CI `[73.70, 83.33]`); whitening, `n<=50` migration, Q-CAM (`141/103/56 / 512`), and KV cache (`1.455s` vs `0.905s`) failed gates. | **Partial pass** (color migration only) |
| **Phase 1** | Initial oracle reader, matched `LeJEPA` vs contrastive screen, 10,000-mutation stream, digit probes, OAKS-B external pilot | Frozen `Qwen3-0.6B` read `230/256` (`89.84%`) familiar MPNet colors (`43.75%` JEPA) but `0/256` unseen 4-digit codes despite `31.25%` per-digit JEPA linear-probe recoverability. Matched `LeJEPA` vs contrastive `C1` was null (`−1.13 pp`, 95% CI `[−5.23, +2.77]`). On OAKS-B, hybrid failed text (`16/128` vs `26/128`). | **Baseline established** |

---

## Phase 4 (Block A): Local Offline Validation on RTX 5070 Ti

Executed completely offline (`HF_HUB_OFFLINE=1`) on `1× NVIDIA GeForce RTX 5070 Ti Laptop GPU` (`12,227 MiB` VRAM), preserving all 265 prior Phase 1–3 checksums in [`results/SHA256SUMS`](results/SHA256SUMS). Detailed tables and error autopsies live in [`docs/FASE4_BLOQUE_A_RESULTADOS.md`](docs/FASE4_BLOQUE_A_RESULTADOS.md) (Spanish) and [`docs/FASE4_INVESTIGACION_CODEX_AUDITORIA.md`](docs/FASE4_INVESTIGACION_CODEX_AUDITORIA.md).

### A3 — Two-Stage Cross-Encoder Migration (`PAWS-Wiki`) & Modern Encoder Screening
Implementation: [`pcl/phase4_migration.py`](pcl/phase4_migration.py) · Tests: [`tests/test_phase4_migration.py`](tests/test_phase4_migration.py) · Artifacts: [`results/phase4/a3_migration.json`](results/phase4/a3_migration.json)

Stage 1 uses `zero_prior_ridge + CSLS` with `n=300` anchors (frozen Top-5 candidates from Phase 3 across 3 seeds, `N=1,536` pre-change queries); Stage 2 reranks those exact 5 candidates with `BAAI/bge-reranker-v2-m3` (`20.44 ms/query`, `2.08 GiB` VRAM; strict Top-5 invariance verified `stage2_r5 == stage1_r5` in 100% of cases):

| Reranker | Direction (`PAWS-Wiki`, pre-change) | Stage 1 R@1 | **Stage 2 R@1** | ΔR@1 (95% paired CI) | R@5 (ceiling) | Rescues / Top-5 errors | Degradations |
|---|---|---:|---:|---:|---:|---:|---:|
| `mmarco-mMiniLMv2` | `minilm → mpnet` | 45.83% | 63.93% | +18.10 pp `[+13.87, +21.94]` | 89.39% | 395 / 669 (59.0%) | 117 |
| `mmarco-mMiniLMv2` | `mpnet → minilm` | 47.59% | 62.96% | +15.36 pp `[+11.85, +19.01]` | 87.50% | 356 / 613 (58.1%) | 120 |
| `mmarco-mMiniLMv2` | `native-mpnet` | 80.21% | 69.99% | −10.22 pp `[−14.84, −5.47]` | 100.00% | 154 / 304 (50.7%) | 311 |
| **`BAAI/bge-reranker-v2-m3`** | **`minilm → mpnet`** | 45.83% | **84.38%** | **+38.54 pp** `[+34.96, +41.99]` | 89.39% | **613 / 669 (91.6%)** | **21** |
| **`BAAI/bge-reranker-v2-m3`** | **`mpnet → minilm`** | 47.59% | **82.42%** | **+34.83 pp** `[+31.58, +37.96]` | 87.50% | **553 / 613 (90.2%)** | **18** |
| `BAAI/bge-reranker-v2-m3` | `native-minilm` | 77.60% | 94.92% | +17.32 pp `[+14.00, +20.77]` | 100.00% | 280 / 344 (81.4%) | 14 |
| `BAAI/bge-reranker-v2-m3` | `native-mpnet` | 80.21% | 94.99% | +14.78 pp `[+11.59, +17.90]` | 100.00% | 245 / 304 (80.6%) | 18 |

- **Modern cross-family alignment (`PAWS-Wiki`, `n=300`, CSLS):** `BGE-M3 → Qwen3-Embedding-0.6B` achieved **62.83% R@1 / 99.48% R@5**, and `Qwen3-Embedding-0.6B → BGE-M3` achieved **61.72% R@1 / 99.28% R@5** (dimensional control `Qwen3-Emb ↔ PCA-384`: **80.92% / 79.62% R@1, 100% R@5**).
- **Hard paraphrase retrieval ceiling (`Factual`, `BM25 R@10 = 0.0013`):** Only `Qwen3-Embedding-0.6B` exceeded 50% native R@5 (**27.15% R@1 / 53.45% R@5** CSLS vs. `mpnet` 43.03%, `bge-m3` 37.63%, `minilm` 18.82%); reranking `qwen3 → pca384` left R@1 flat (`28.71% → 28.97%`, 95% CI `[−3.97, +4.23]`).

### A2 — `LongStream` In-Context Diagnosis (`Qwen3-1.7B`)
Implementation: [`pcl/phase4_icl.py`](pcl/phase4_icl.py) · Tests: [`tests/test_phase4_icl.py`](tests/test_phase4_icl.py) · Artifacts: [`results/phase4/a2_icl.json`](results/phase4/a2_icl.json)

- **Bit-exact greedy parity:** `16/16` exact token match through token 256 against Phase 3 traces ([`results/phase3/reader0-ep31.jsonl.gz`](results/phase3/reader0-ep31.jsonl.gz)).
- **Refuted truncation-artifact hypothesis:** Raising `max_new_tokens` to 512 (`17/64` closed `</think>`) and 1,024 (`50/64` closed `</think>`, 0 format errors) on `longstream-1024/text` still yielded **0/64 (0.00%)** accuracy (`0/64` wrong-to-correct transitions; `32/64` stale errors).
- **2-sentence oracle vs. 2-step decomposition:** On the exact same 2 decisive sentences (`oracle_2sent`, `N=256`), `Qwen3-1.7B` achieved **100.00% (256/256)** both with (`395.2 s`) and without (`7.6 s`) thinking. Under 2-step decomposition inside `1024`/`2048`-token streams, hop-1 scored **0/256**, and even given the gold hop-1 team (`decomp_hop2_gold`), accuracy was only **28/256 (10.94%)** at 1024 tokens and **13/256 (5.08%)** at 2048 tokens.

### A1 — Decoupled Bitemporal Recalibration (`G-TEMP-v4`)
Implementation: [`pcl/phase4_temporal.py`](pcl/phase4_temporal.py) · Tests: [`tests/test_phase4_temporal.py`](tests/test_phase4_temporal.py) · Artifacts: [`results/phase4/a1_temp_v4.json`](results/phase4/a1_temp_v4.json)

- Decoupled disjoint calibration (`Cal-Ingest` 64 worlds + `Cal-Emit` 64 worlds) tested on 256 held-out worlds × 3 seeds (`55,296` queries).
- Achieved **100.00%** clean conditional precision across all 10 answerable strata, **0.00% FAR** under omission, and **+7.94 pp** `C2` gain on `misbinding/0.1/unknown` (`p_holm = 0.0004`, cutting false accepts `16.28% → 8.33%`).
- Cleanly failed both `pass_phase3_literal=False` and `pass_v4_feasible=False` (grouped-quantile coverage dropped `stable20/50` to `9.77%`, `count` to `26.17%`, `compare` to `21.48%`), keeping `G-EXTRACT-v4` blocked without post-hoc threshold tuning ([`results/phase4/a1_extract_v4_pilot.json`](results/phase4/a1_extract_v4_pilot.json)).

---

## Phase 1–3 Core Results

### Continual Memory After 10,000 Mutations (Phase 1)

- Starting from 1,000 records, the system ingested 7,500 insertions, 2,000 replacements, and 500 retractions. A question-driven lexical retriever recovered `400/400` answerable records and rejected `240/240` empty lookups (`0/125` on 2-hop supports). With retrieved text, frozen Qwen answered `400/400`; with a single pooled MPNet vector, it answered `197/200` colors and `0/200` four-digit codes. [FROZEN_STREAM.md](docs/FROZEN_STREAM.md) · [REPRODUCE_TRAINED_STREAM.md](docs/REPRODUCE_TRAINED_STREAM.md)
- With known subject and writing template, exhaustive dictionary lookup recovered `20/20` codes from MPNet vectors; a learned iterative reader recovered `14/20` (MPNet) and `12/20` (JEPA), dropping to `4/192` and `1/192` on unseen templates. A 4-position contextual reader recovered `200/200` 4-digit codes (including 19 leading-zero codes) at `6,144 bytes/value` vs. `2 bytes` for a typed control. [slot_stream/report.json](results/slot_stream/report.json)

### Initial Oracle-Reader Pilot & Matched Objectives (Phase 1)

| Evidence given to frozen Qwen3-0.6B | Color answers correct | Both versions correct per subject | New four-digit codes correct |
| --- | ---: | ---: | ---: |
| Oracle text | 256/256 | 128/128 | 256/256 |
| MPNet vector | 230/256 | 104/128 | 0/256 |
| Released JEPA vector | 112/256 | 19/128 | 0/256 |
| Empty evidence | 0/256 | 0/128 | 0/256 |

![Factual discrimination across eight field types and exact answers from frozen Qwen](results/factual_fidelity.png)

- **Digit probes ([DIGIT_PROBE.md](docs/DIGIT_PROBE.md)):** Position-specific linear probes recovered **31.25%** per-digit accuracy (`2/256` full strings) from JEPA vs. **24.51%** (`0/256`) from MPNet (`+6.74 pp`, 95% CI `[3.42, 9.96]`), showing partial exact information survives encoding despite soft-prompt readout failure.
- **Matched LeJEPA vs. contrastive screen ([objectives-800/summary.json](results/objectives-800/summary.json)):** On 2,560 lexically balanced two-binding swap tests after 800 updates from the same BERT initialization, fact-preserving LeJEPA scored **49.61%** vs. contrastive **50.74%** (paired difference **−1.13 pp**, 95% CI `[−5.23, +2.77]`).
- **OAKS-B external temporal pilot ([OAKS_PILOT.md](docs/OAKS_PILOT.md)):** Across 12 streams (`77,770` transitions), `94.14%` of gold answers remain unchanged across adjacent chunks; on an 8-stream change-enriched panel (`128` queries), frozen Qwen answered `26/128` (text), `16/128` (latent), and `16/128` (hybrid).

### Phases 2 & 3 Highlights

- **Phase 2 ([FASE2_RESULTADOS_OBTENIDOS.md](docs/FASE2_RESULTADOS_OBTENIDOS.md)):** `JEPA → MPNet` migration preserved color reading (`235, 232, 235 / 256` vs. `33/256` permuted control; `+78.52 pp`, 95% CI `[73.70, 83.33]`), while whitening, `n<=50` synthetic migration, Q-CAM, and KV-cache acceleration failed preregistered thresholds.
- **Phase 3 ([FASE3_RESULTADOS_OBTENIDOS.md](docs/FASE3_RESULTADOS_OBTENIDOS.md)):** Officially closed as **Branch D** (negative boundary): `180` pytest passed, `672/672` Phase 2 replay, PAWS-Wiki `ridge + CSLS` (`n=300`) at `47.59% / 45.83%` R@1 (`87.50% / 89.39%` R@5), and systems ceiling (`G-SYS-0`) p95 latency ratio `0.1547` (0.6B) / `0.1176` (1.7B).

---

## Reproduce & Run Tests

The experiments load cached Hugging Face snapshots offline (`HF_HUB_OFFLINE=1`). See [the runtime guide](docs/RUNTIME.md) and [the memory CLI guide](docs/USAGE.md).

```powershell
$py = (Resolve-Path '..\marine-echo-jepa\.venv\Scripts\python.exe').Path
$env:HF_HUB_OFFLINE = '1'

# Full test suite & Phase 4 tests
& $py -m pytest -q
& $py -m pytest -q tests/test_phase4_migration.py tests/test_phase4_icl.py tests/test_phase4_temporal.py

# Phase 1 pilot reproduction
& $py -m pcl.e1 --out runs/e1
& $py -m pcl.reader --stage p0 --conditioning center-rms --out runs/p0-calibrated
& $py -m pcl.reader --stage e2 --p0 runs/p0-calibrated --out runs/e2
& $py -m pcl.stream --seed 20261205 --partition pilot --output runs/stream
```

---

## Documentation Index

| Document | Contents |
|---|---|
| [Phase 4 Block A results (ES)](docs/FASE4_BLOQUE_A_RESULTADOS.md) | A3 two-stage reranking & modern encoders, A2 `LongStream` diagnosis, A1 `G-TEMP-v4` audit |
| [Phase 4 roadmap & forensic audit (ES)](docs/FASE4_INVESTIGACION_CODEX_AUDITORIA.md) | Item-level separation of Phase 3 failures vs. protocol bugs and Block A/B design |
| [Phase 3 confirmatory results (ES)](docs/FASE3_RESULTADOS_OBTENIDOS.md) | Branch D negative boundary, `G-DIAG-J`, `G-READER-0`, `G-MIG-v3`, `G-TEMP-v3`, `G-SYS-0` |
| [Phase 2 execution & results (ES)](docs/PHASE2_EXECUTION_ES.md) | `JEPA → MPNet` migration, whitening, Q-CAM, and KV-cache measurements |
| [Technical report (ES)](docs/MEMORIA_TECNICA.md) | Architecture, training chronology, and verification procedures |
| [Implementation plan](docs/IMPLEMENTATION.md) | Component boundaries, phased execution, and audit requirements |
| [Methods](docs/METHODS.md) | Splits, estimands, controls, and statistical thresholds |
| [Binding-swap follow-up](docs/BINDING_SWAP.md) | Paired two-binding evaluation holding lexical overlap constant |
| [Memory protocol](docs/MEMORY.md) | Versioning, replay, retrieval, migration, and external validation |
| [Adaptation & objective budgets](docs/ADAPTATION.md) | Matched objectives (`C1`, `J1`, `Jbad`) and anchor-based alignment |
| [Digit probe](docs/DIGIT_PROBE.md) | Per-position readout of unseen codes and wrong-vector controls |
| [External audit](docs/EXTERNAL_AUDIT.md) | Changing versus unchanged answers in OAKS-BABI |
| [Run ledger](docs/RUN_LEDGER.md) | Calibration repairs, provenance, scope, and gated experiments |
| [Supplied proposal](proposal/README.md) | Original research design, references, and archive checksums |
