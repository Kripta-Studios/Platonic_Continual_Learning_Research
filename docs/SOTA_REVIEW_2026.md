# State of the Art Review (2023–2026): Frozen-LLM Latent Memory, Platonic Alignment, and Temporal Belief Revision

This review synthesizes the 2023–December 2026 literature across the five research questions of `Platonic_Continual_Learning_Research` (baseline commit `c4da412`) and maps each empirical result in the repository onto its theoretical and mechanistic counterpart in the current literature.

## 1. Latent, Soft-Token, KV-Cache, and Neural Memory for Frozen LLMs

Recent work separates into three paradigms based on where memory enters the model (input embedding space, attention KV cache, or model parameters) and whether the language model backbone remains strictly frozen.

### 1.1 Comparative Landscape

| System | Reference | Frozen LLM | Memory Unit | Independently Updatable | Verified Headline Result |
|---|---|---:|---|---:|---|
| AutoCompressors | Chevalier et al. (EMNLP 2023, `arXiv:2305.14788`) | No | Recursive summary soft tokens (6–40x) | Partial (sequential) | Compresses up to 30,720 tokens; cannot transfer to untuned LLM |
| ICAE | Ge et al. (ICLR 2024, `arXiv:2307.06945`) | Yes | 32–128 soft slots per 512 tokens (4–16x) | Yes (per chunk) | ~1% LoRA encoder params; 4x compression near uncompressed PPL |
| xRAG | Cheng et al. (NeurIPS 2024, `arXiv:2405.13792`) | Yes | 1 dense retrieval vector + MLP bridge | Yes (vector store) | 3.53x fewer FLOPs; loses 72% of entities on reconstruction audits |
| COCOM | Rau et al. (`arXiv:2407.09252`, 2024) | No (LoRA) | $k = \lceil n/\xi \rceil$ context embeddings ($\xi \in [4,128]$) | Yes (offline per doc) | Up to 5.69x faster generation, 22x fewer GFLOPs; within 4 EM at $\xi=4$ |
| PISCO | Louis et al. (Findings ACL 2025, `arXiv:2501.16075`) | No (LoRA) | Multi-token soft embeddings via seq-level KD | Yes (offline per doc) | +8% avg QA over COCOM, +20% over xRAG at 128x; 5.7x speedup at 16x |
| Memorilla | Fallahpour et al. (`arXiv:2610.21375`, Oct 2026) | Yes | Frozen doc embeddings $\to$ Perceiver $\to$ 16 soft tokens | Yes (append-only) | 84.33% vs 80.43% full-context on FactKG (108x fewer tokens, 27x lower latency) |
| LPM | Das et al. (Findings EMNLP 2026, `arXiv:2606.20911`) | Yes | Per-user $N$-slot matrix + cross-attn soft prompts | Per-user grad update | +8.8% over LoRA & +8.3% over RAG on PersonaMem v1; 64x smaller KV |
| MemGen | Zhang et al. (`arXiv:2509.24704`, 2025/2026) | Yes | On-demand woven $K$ latent reasoning tokens | External cue bank | +38.22% over ExpeL/AWM, +13.44% over GRPO across 8 agent benchmarks |
| LatentMem | (`arXiv:2602.03036`, EMNLP 2026) | Yes | Raw trajectory bank $\to$ role-aware latent tokens | Yes (append-only) | Up to +19.36% over vanilla MAS; +7.10% OOD generalization on PDDL |
| KBLaM | Wang et al. (`arXiv:2410.10450`, 2024) | Yes (attn adapter) | 1 KV pair per triple via frozen encoder + linear maps | Yes (zero-retrain) | >10k triples in 8B LLM on 1x A100; linear $O(N)$ compute scaling |
| CacheGen | Liu et al. (SIGCOMM 2024, `arXiv:2310.07240`) | Yes | Delta-encoded, layer-quantized KV bitstreams | Yes (per chunk) | 3.5–4.3x smaller KV size; 3.2–3.7x lower fetch+process delay |
| CacheBlend | Yao et al. (EuroSys 2025, `arXiv:2405.16444`) | Yes | Precomputed chunk KV + selective token recompute | Yes (non-prefix) | 2.2–3.3x lower TTFT, 2.8–5x throughput at full-prefill accuracy |
| Block-Attention | Ma et al. (ICLR 2025, `arXiv:2409.15355`) | No (block FT) | Independently encoded chunk KV + RoPE re-position | Yes (per block) | Within $\le 1\%$ of full RAG; 98.7% lower TTFT at 32K context |
| TurboRAG | Lu et al. (EMNLP 2025, `arXiv:2410.07590`) | No (light FT) | Offline chunk KV + reordered RoPE | Yes (order-agnostic) | Up to 9.4x (avg 8.6x) TTFT reduction at comparable RAG accuracy |
| Cartridges | Eyuboglu et al. (ICLR 2026, `arXiv:2506.06266`) | Yes | Offline Self-Study distilled prefix KV cache | Static (retrain on edit) | 38.6x less memory, 26.4x throughput; 128K $\to$ 484K effective context |
| MemoryLLM / M+ | Wang et al. (ICML 2024 `2402.04624`; ICML 2025 `2502.00592`) | No | Layer-wise latent pool + M+ long-term bank | Self-updatable | Extends retention from <20K to >160K tokens |
| Memory Layers at Scale | Berges et al. (ICML 2025, `arXiv:2412.09764`) | No | Sparse product-key KV layers (up to 128B params) | No (grad trained) | Beats 2x compute dense models on factual QA |
| Titans / MIRAS / ATLAS / MC | Behrouz et al. (NeurIPS 2025 `2501.00663`; `2505.23735`; ICLR 2026; `2602.24281`) | No | Test-time-trained deep MLP memory + Memory Caching | Online test-time grad | ATLAS >80% on 10M BABILong; MIRAS concedes fixed-state recall gap vs attention |

### 1.2 Consensus: Where Latent Memory Beats Retrieved Text vs. Where It Fails

Across Memorilla (`2610.21375`), LPM (`2606.20911`), Łajewska et al. (Findings EMNLP 2025, `arXiv:2503.19114`), and MemoRAG (`2409.05591`), a consistent two-regime boundary holds:

1. **Where latent/compressed memory beats retrieved text:**
   - *Long-context prefill and KV bandwidth:* Compressing 2,000–32,000 text tokens into 16–128 soft tokens or precomputed block KV cuts prefill TTFT by 2–27x and KV memory by 38–64x.
   - *Multi-entity relational synthesis and noisy long histories:* On FactKG, Memorilla beats full context (84.33% vs 80.43%) and widens its margin over RAG-50 from +4.23 pp (1 entity) to +7.59 pp (4+ entities). On implicit preference/personalization queries with low lexical overlap (PersonaMem, NarrativeQA "Why/How"), query-conditioned latent readouts outperform RAG.
2. **Where verbatim text or token-level KV dominates:**
   - *High-entropy exact values:* On NarrativeQA "Who"/"Which" entity lookups, RAG-50 beats Memorilla (+3.45 / +2.93 ROUGE-L). LPM reports systematic failures on exact dates and counts. Łajewska et al. (`2503.19114`) measure only 28% entity preservation in xRAG (14–22% on DATE, 13–26% on CARDINAL numbers; even 8-vector PISCO loses 40–50% of dates and numbers).
   - *Short atomic passages:* On PubMedQA (324 tokens across 4 abstracts), text pruning (LLMLingua-2: 69.0%) decisively beats latent compression (Memorilla: 59.0%). On 41-byte atomic facts, soft-token slots provide near-zero token savings while paying encoder/projection overhead.

---

## 2. Fundamental Limits of Single Global Embeddings and Embedding Inversion

Five converging 2025–2026 theoretical and empirical results explain why single pooled embeddings fail on exact high-entropy facts and multi-entity bindings:

1. **Combinatorial Dimension Wall (`Weller et al., ICLR 2026, arXiv:2508.21038`):** Realizing every $k$-subset of $n$ documents with cosine margin $\gamma$ on the unit sphere requires $d \ge \log\binom{n}{k} / \log(1 + 1/\gamma)$. Even under idealized test-set optimization, single-vector embeddings collapse on the natural-language LIMIT benchmark while sparse BM25 reaches 85.7% R@2 / 93.6% R@20 (97.8% / 100% on LIMIT-small).
2. **The "One Vector, One Fact" Capacity Law (`Kennedy & Kennedy, 2026`):** Across 9 encoder stacks (including `all-mpnet-base-v2`, E5, BGE-M3, Nomic, Qwen3-Embedding-0.6B, MiniLM, and untrained mean-pooled BERT), embedding $K$ independent entity–value facts into a single vector yields only $\approx 1.0\text{–}1.6$ linearly recoverable facts. Trained 3-layer MLPs and xRAG projectors feeding frozen `Qwen3-1.7B` never beat a linear ridge probe (collapsing to 0.03–0.05 at $K \ge 4$). Surviving factual detail resides in **low-variance tail directions** (destroyed by PCA truncation, preserved by isotropic scalar quantization).
3. **Frozen-Reader Multi-Payload Routing Wall (`Kennedy & Kennedy, 2026, §9`):** Even when each atomic fact is embedded separately into decodable soft tokens (95% single-fact accuracy on `Qwen3-1.7B`), concatenating $K=2$ projected soft payloads drops frozen `Qwen3-1.7B` to 0.07–0.14 because the frozen backbone cannot route attention across multiple uncalibrated soft-token blocks.
4. **Adversarial Near-Duplicate Collapse (`Facts as First Class Objects, arXiv:2603.17781`, Mar 2026):** Near-identical entity–value records differing only in numeric values embed at cosine similarity $> 0.97$, collapsing single-vector dense P@1 to 20.0% where exact/hybrid lookup reaches 100.0%.
5. **Embedding Inversion vs. Amortized Readout:**
   - Iterative re-embedding inversion (**Vec2Text**, Morris et al., EMNLP 2023, `arXiv:2310.06816`) reaches 92.0% exact match on matched 32-token GTR-NQ inputs using 50 feedback steps, but the ACM RecSys 2025 reproduction audit (**Seputis et al., `arXiv:2507.07700`**) documents sharp collapse under length/domain mismatch (14.8% $\to$ 3.4% EM) and quantization/noise sensitivity.
   - Training-free cross-domain inversion (**Zero2Text**, Kim et al., `arXiv:2602.01757`, Feb 2026; **ZSInvert**, `arXiv:2504.00147`; **ALGEN**, ACL 2025, `arXiv:2502.11308`) and single-hidden-state decoding (**Rep2Text**, `arXiv:2511.06571`) recover semantic gist and some proper nouns (e.g., 26.08 ROUGE-L at 32 tokens), not reliable arbitrary alphanumeric codes across unseen phrasings.
   - **Multi-vector late interaction** (**ColBERTv2**, **PyLate** `2508.03555`, **GTE-ModernColBERT**, **ColBERT-Zero** `2602.16609`) bridges the exactness–paraphrase trade-off: on LIMIT-small, GTE-ModernColBERT reaches 83.5% R@2 / 97.6% R@10, and under synonym substitution where BM25 drops 89% (97.8% $\to$ 10.6%), ColBERT retains 2.4x higher recall (25.6%).

---

## 3. Platonic Representation Hypothesis, Text/LLM-JEPA, and Cross-Encoder Alignment

### 3.1 Boundary Conditions of the Platonic Representation Hypothesis (2024–2026)

Following **Huh et al. (ICML 2024, `arXiv:2405.07987`)**, 2025–2026 studies established exactly *what* converges across models and *what* does not:

- **Structure converges; exact metric geometry does not:** **Gröger, Wen, & Brbić (PMLR v306, `arXiv:2602.14486`, 2026)** (*An Aristotelian View*) show that null-calibrated CKA/Procrustes scaling largely vanishes while local neighborhood overlap (mKNN) stays robust. **You et al. (`arXiv:2609.27252`, 2026)** disentangle relational structure from metric geometry and show that tightening distance tolerance ($\tau: 1 \to 10^{-2}$) crushes agreement from ~85% to ~5.5%.
- **Coarse categorical convergence vs. instance granularity:** **Koepke et al. (`arXiv:2604.18572`, 2026)** (*Back into Plato's Cave*) show fixed-$k$ mutual $k$NN drops from 0.135 (WIT-1024) to 0.008 (LAION-15M) while proportional-$k$ overlap stays stable. **Bangachev, Bresler, & Polyanskiy (`arXiv:2605.28870`, 2026)** prove alignment rests on linear object–attribute structure and scales with token frequency—rare/unseen strings suffer high finite-sample noise.
- **JEPA Theory & Platonic View Search:** **LeJEPA** (Balestriero & LeCun, `arXiv:2511.08544`, 2025) introduces SIGReg isotropic Gaussian regularization. **Proving and Improving PRH with JEPAs** (`arXiv:2610.39302`, 2026) proves whitened JEPAs recover top eigenvectors of the positive-pair Markov operator up to orthogonal rotation, with alignment concentrated in leading principal directions (correlation ~0.70 on PC-1 dropping to ~0.10 by PC-60). **Platonic Reasoning** (`arXiv:2611.41696`, 2026) proves any frozen anchor imposes an irreducible nuisance ceiling and introduces Platonic View Search (PVS). Critically, good-view invariance *by construction* discards lexical detail that varies across views unless preserved across every positive pair.
- **Language JEPA Caveat:** **LLM-JEPA** (Huang, LeCun, & Balestriero, `arXiv:2509.14252`, 2025) preserves exact syntax (e.g., NL $\to$ Regex 51.95% $\to$ 71.10%) specifically by *retaining* autoregressive $\mathcal{L}_{\text{LLM}}$ alongside paired-view JEPA loss. By contrast, **The JEPA Paradox in Language** (**Dinh & Vo, `arXiv:2607.23531`, 2026**) proves pure masked-text latent prediction violates conditional concentration, causing centroid regression, rank degeneration, and cosine collapse.

### 3.2 Cross-Encoder Alignment & Unsupervised Translation (2023–2026)

| Method | Reference | Supervision | Key Mechanism & Result |
|---|---|---|---|
| Relative Representations | Moschella et al. (ICLR 2023, `2209.15430`) | Shared anchors | Cosine coordinates vs anchors; vulnerable to anisotropy and mean shift |
| Latent Space Translation | Maiorca et al. (NeurIPS 2024, `2311.00664`) | Paired anchors | Standardized Procrustes/affine stitching; rank-limited when $N \ll d$ |
| Latent Functional Maps (LFM) | Fumero et al. (NeurIPS 2024, `2406.14183`) | 5–300 anchors (or unsup) | Linear map between $k$NN Graph Laplacian eigenbases; $>0.8$ MRR with 5 anchors (0.99 at 300) vs Procrustes 0.00/0.32 |
| PARAM + WIP | Svendsen et al. (`2605.30596`, 2026) | Support set | Prototype anchors + Whitened Inner Product; fixes anisotropy & cross-dim stitching ($768 \leftrightarrow 2048$) |
| HGA | Ryan et al. (`2608.28840`, 2026) | Unsup or few anchors | Direct $R \in O(d)$ maximizing hyperspherical geodesic kernel affinity |
| vec2vec | Jha et al. (`2505.12540`, 2025/2026) | Unsupervised (50K–1M) | Residual MLP + GAN/cycle/VSP; 0.92–0.96 cos, 91–100% top-1 on 8k NQ docs; sharp drop at 10K samples (0.01 top-1) |
| mini-vec2vec | Dar (`2510.02348`, 2025/2026) | Unsupervised (60K) | Centering + $k$-means/QAP + iterative Procrustes SVD in <10 min CPU; matches/beats vec2vec; proves mean vector is 30–70% of raw norm |

---

## 4. Temporal QA, Belief Revision, and Changing-Knowledge Benchmarks (2024–2026)

1. **OAKS (`Kim et al., ACL 2026, arXiv:2603.07392`):** Streams 2k-token chunks (OAKS-B: 128k tokens, 65 chunks, avg 4.7 changes/Q; OAKS-N: novels). Even Gemini 3 Pro Thinking achieves only 66.3% on OAKS-B (55.6% on Frequent updates). Naive RAG(30) hurts Gemini 3 Pro (66.3% $\to$ 51.3%). On Qwen2.5-7B-Instruct, RAG(30) scores 32.4%, MemAgent 31.3%, A-MEM 30.3%, and **HippoRAG 2 collapses to 20.8%** because static triple graphs lack temporal invalidation.
2. **Obsolescence Bias in Neural Rerankers (`FRESCO, EMNLP 2026 Findings, arXiv:2604.14227`):** Standard neural rerankers exhibit an **84%–98% Obsolete Ratio** on recency queries over evolving Wikipedia pages even when timestamps are prepended.
3. **2026 SOTA Belief-Revision Architecture Pattern:** Four independent 2025–2026 systems converge on the same architectural core:
   - **Bi-temporal non-destructive versioning** (event valid time + transaction time, invalidation pointers, never hard-deleting): **Zep / Graphiti** (`arXiv:2501.13956`, 71.2% vs 60.2% on LongMemEval), **Engram** (`arXiv:2606.09900`, 83.6% vs 73.2% full-context on 500-Q LongMemEval-S at 8x fewer tokens, proving hybrid structured facts + raw chunks is load-bearing), **BELIEFMEM** (EMNLP 2026 Findings, AGM/Hansson belief revision, 85.5% on LoCoMo).
   - **Pre-retrieval status resolution & explicit historical tagging:** **TEM** (`arXiv:2610.21900`, Oct 2026) computes `ACTIVE` vs `HISTORICAL` over the full $(\text{norm}(s), r)$ version group *before* retrieval; explicit historical tags alone add **+17.1 to +56.0 points** over identical untagged chronological facts. **EvoWiki** (`arXiv:2608.23265`) enforces an at-most-one `ACTIVE` invariant per entity–attribute chain (+9.72/+10.00 pts across 6 benchmarks).
   - **Deterministic dependency propagation:** **StateMem** (`arXiv:2608.19652`, Aug 2026) adds $O(|E|)$ zero-LLM-call `needs_recheck` invalidation across dependent claims, lifting 6 RAG/memory backends by +32 to +67 pts (+15 to +32 pts purely from state structure in length-matched controls).
4. **Companion Benchmarks:** **LongMemEval-S** (ICLR 2025, `2410.10813`, 500 Qs covering knowledge updates, temporal reasoning, and native abstention across 115k-token sessions), **MemoryAgentBench** (`FactConsolidation`), **StateMemBench** (`2608.19652`), and **ChronoQA** (2025).

---

## 5. Direct Mapping: How 2025–2026 SOTA Explains Repository Findings (`c4da412`)

| Repository Finding (`c4da412`) | Exact Mechanistic Explanation in 2025–2026 SOTA | Direct Phase-2 Consequence |
|---|---|---|
| Single MPNet vector reads 197/200 colors but 0/200 4-digit codes (`FROZEN_STREAM.md`); `native_gate` gets 19/64 canonical / 0/64 reserved (`NATIVE_GATE.md`) | Kennedy & Kennedy (2026) ~1-fact law & tail low-variance exact values; Bangachev et al. (2026) frequency noise; Łajewska et al. (2025) cardinal/date collapse | Retire single global vectors as direct verbatim value carriers |
| Exhaustive inversion gets 20/20 (`GLOBAL_INVERSION.md`) with $\Delta\cos \sim 10^{-4}$, yet unseen-template iterative inversion collapses 41/64 $\to$ 4/192 (`ITERATIVE_INVERSION.md`) | Vec2Text fixed-point sensitivity & Seputis et al. (2025) distribution/quantization fragility; template shift swamps tail-variance digit coordinates | Close template-locked single-vector inversion |
| Balanced two-binding swap sits at ~50% for MPNet, JEPA, and 800-step LeJEPA (`BINDING_SWAP.md`, `OBJECTIVE_BUDGET.md`) | Single-vector pooling collapses role bindings; Dinh & Vo (2026) language JEPA non-concentration; Balestriero & LeCun (`2610.39302`) invariance erasure | Use multi-vector contextual token states (`Q-CAM` / ColBERT-style), not single pooled vectors |
| OAKS-B `latent` gets 0/32 on `simple_facts` and `hybrid` misses latency (`1.078x` amortized, `1.125x` p95; `OAKS_PILOT.md`) | Kennedy & Kennedy (§9) frozen-LLM multi-payload routing wall (3x8 concatenated prefixes) + short-sentence compression inversion (41 B facts $\to$ 1.2% token drop) | Test latent compression *only* in long-context regimes ($L \ge L^*$) via query-conditioned readout, gated by a hardware break-even curve |
| OAKS-B retrieval gives identical inputs on 18/32 transitions (`OAKS_SUPPORT_AUDIT.md`); 2-hop stream retrieval gets 0/125 (`RESULTS.md`) | FRESCO (2026) reranker obsolescence + HippoRAG-2 invalidation gap + single-shot top-$k$ insufficiency for multi-hop/aggregation | Build pre-retrieval bi-temporal state engine (TEM tags + StateMem + 3-channel hybrid RRF + multi-operator planner) |
| Post-switch color alignment gives 0/40 (legacy 10-anchor) and 11/40 (300-anchor) despite 240/240 text-routed offline colors (`TRAINED_VIEW_SEARCH.md`, `FROZEN_STREAM.md`) | Anisotropy (`PC1=91.67%`, mean = 98.3% raw JEPA energy), identity-prior ridge across unrelated bases, rank-9 starvation, and You et al. (2026) structure-vs-metric gap | Fix geometry/whitening (`WIP`, `LFM`, `PARAM/HGA`, `mini-vec2vec`), decouple zero-reindex retrieval migration (`384d ↔ 768d`) from fragile MLP projection |
