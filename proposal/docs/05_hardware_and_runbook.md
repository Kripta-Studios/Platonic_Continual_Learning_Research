# Hardware plan and execution runbook

**Status: documentation only.** No training, GPU profiling, checkpoint compatibility test, or experimental evaluation has been run for this package. Numerical storage figures below are arithmetic estimates from declared dimensions. Execution budgets are proposed limits, not measured runtimes.

This runbook targets an RTX 5070 Ti with **12 GB VRAM and 32 GB host RAM**. Verify the actual device and available memory before execution. Use Qwen3-0.6B for plumbing and Qwen3-1.7B for the main study, with BF16 weights, frozen decoder parameters, and thinking disabled.

## 1. Build a small, auditable environment

Start from an isolated environment and resolve immutable model and repository revisions. Record the driver, CUDA runtime, PyTorch, Transformers, tokenizer, JEPA implementation, and optional acceleration packages. The [PyTorch installation selector](https://docs.pytorch.org/get-started/) and its [Blackwell guidance](https://pytorch.org/blog/pytorch-2-12-release-blog/) are the reference; old install commands inside a research repository are not a compatibility guarantee.

Use PyTorch SDPA initially. A custom attention kernel is an optimization to validate later, not a prerequisite for the scientific question. Keep an existing working environment if it supports the required operations; Linux or WSL2 is a practical option when a dependency requires it.

Download only the released encoder's **text_jepa** subdirectory from [galilai-group/platonic-captioner-photo](https://huggingface.co/galilai-group/platonic-captioner-photo/tree/main/text_jepa). The [official application loader](https://github.com/galilai-group/platonic-reasoning/blob/main/platonic_reasoning/captioner.py) constructs additional components; loading the whole application defeats the small-encoder plan. Preserve its tokenizer and representation extraction. Audit encoder outputs in FP32 before accepting a checked BF16 path.

## 2. Understand the memory arithmetic

The [Qwen3-1.7B configuration](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json) specifies hidden width 2,048, 28 layers, eight KV heads, and head dimension 128. Nominal BF16 parameter storage is

\[
1.7\times10^9\times2=3.4\times10^9\text{ bytes}
\approx3.17\text{ GiB}.
\]

This does not predict peak VRAM. Activations, logits, buffers, kernel workspaces, fragmentation, and display use are additional.

The main reader is a 768→512→16,384 projector, followed by reshaping into eight 2,048-dimensional prefix embeddings. Including biases:

\[
P=(768\cdot512+512)+(512\cdot16{,}384+16{,}384)
=8{,}798{,}720.
\]

Its BF16 weights occupy approximately 17.60 MB. A conservative 16-bytes-per-trainable-parameter allowance is approximately 140.78 MB for weights, gradients, and optimizer-related state; the actual implementation determines the breakdown. The decoder activation graph can exceed these reader costs substantially.

Keep compact fact vectors on the CPU:

| Representation | Bytes per fact | 100,000 facts |
| --- | ---: | ---: |
| 768-dimensional BF16 latent | 1,536 | 153.6 MB |
| Eight expanded BF16 prefix tokens | 32,768 | 3.2768 GB |

Generate prefixes for retrieved records on demand. Retrieval keys, original text, metadata, history, and indexes add storage. A short plaintext fact can occupy fewer bytes than its vector.

For scale, a conventional BF16 inference KV cache at batch one and sequence length 512 has nominal size

\[
2\cdot28\cdot8\cdot128\cdot512\cdot2
=58{,}720{,}256\text{ bytes}=56\text{ MiB}.
\]

The leading factor represents keys and values. This is a cache calculation, not a training-activation estimate. Backpropagation stores other tensors, and generation extends the sequence. Treat model weights, persistent memory, temporary activations, and query caches as separate categories.

Aim below **10.5 GiB peak reserved VRAM** and **24 GiB host process RSS**, subject to actual available resources. These are operating targets, not guarantees. Avoid simultaneous GPU training jobs, duplicated worker caches, and loading all experimental models together.

## 3. P0: verify the instrument before testing the hypothesis

First verify device identity, available VRAM, BF16 computation, and a representative attention backward pass. Load only one decoder and the needed reader. Confirm chat-template handling, prefix placement, padding, attention masks, position handling, and answer-label alignment.

Next overfit **32 diagnostic facts** through the latent interface. This is an implementation test, not a generalization result. Check:

- Reader gradients are nonzero and finite.
- Decoder parameters remain unchanged.
- The answer loss actually decreases.
- Text and latent routes use the same answer parser.
- Save/reload preserves outputs under the fixed decoding policy.
- A fresh process with reloaded external memory reproduces the answers.

If this fails, inspect the interface before concluding that latent factual transmission is impossible. Common suspects are labels shifted incorrectly, prefix positions excluded by a mask, answer tokens truncated, or the projector disconnected from the loss.

### Frozen weights still require a backward path

Set decoder parameters to require no gradients, but retain autograd through its forward pass while training the reader. If \(z\) is a fact vector, \(P_\theta\) the reader, and \(L\) the frozen decoder, the necessary derivative is

\[
\nabla_\theta\mathcal L
=\frac{\partial\mathcal L}{\partial L}
\frac{\partial L}{\partial P_\theta(z)}
\frac{\partial P_\theta(z)}{\partial\theta}.
\]

Wrapping the decoder forward in a no-gradient context removes this path. Freezing parameters saves parameter gradients and optimizer state; it does not eliminate activations needed to differentiate with respect to the prefix. Use no-gradient encoding when caching a frozen encoder's outputs. During reader training, use activation checkpointing if needed and verify gradient flow afterward.

## 4. Profile representative work

After startup warm-up, measure **100 representative training microbatches**, 100 short-answer queries, and a separate two-hop set. Record how many warm-up iterations were excluded. Synchronize device work at timing boundaries when measuring individual GPU operations, and also measure complete wall-clock requests including retrieval and transfers.

Report peak allocated VRAM, peak reserved VRAM, host RSS, microbatch time, optimizer-update time, query median and tail latency, output lengths, and whether CPU offload occurred. Keep power and thermal conditions in the run manifest. Do not equate reserved allocator memory with live tensor memory.

Project run time from measured work:

\[
\widehat T
=U\,\widehat t_{\mathrm{update}}
+N_{\mathrm{eval}}\,\widehat t_{\mathrm{query}}
+\widehat T_{\mathrm{encoding,IO,calibration}}.
\]

Include validation, checkpointing, and final evaluation. Distinguish microbatches from optimizer updates: sixteen accumulated decoder microbatches form one update. No GPU-hour promise is justified before this profile exists.

## 5. E1: train and cache encoders separately

Screen the released 109M encoder, all-mpnet-base-v2, and unchanged BERT. This compares available checkpoints, not the causal effect of their training objectives. Then compare contrastive training and LeJEPA from the **same pretrained BERT initialization**, using matched facts, views, and selection budgets.

The pilot encoder budget is **800 updates, true batch 64 facts, maximum length 64**. Each fact has exactly **two complete global views and zero local views**. Thus batch 64 means 128 input sequences, or 8,192 padded input tokens at length 64. Disable additional span crops, token deletion, and masking that would remove verified fields.

Use the global-only [LeJEPA wrapper](https://github.com/galilai-group/platonic-reasoning/blob/main/platonic/lejepa.py) and record the actual [loss implementation](https://github.com/galilai-group/stable-pretraining/blob/main/stable_pretraining/methods/lejepa.py) revision and resolved SIGReg settings. Do not invent a default regularization coefficient.

If batch 64 does not fit, use true batch 32 for every compared trained objective and revisit regularization on validation only. Gradient accumulation does not make SIGReg observe a larger joint batch distribution. Count hard-negative records and extra forward passes consistently.

After encoder selection, cache features with split membership, record IDs, encoder revision, and normalization metadata. Use memory-mapped arrays when useful. Unload the training encoder and its optimizer before training readers.

## 6. E2: train the small reader under a declared budget

Use 20,000 bootstrap facts and approximately 50,000 generated QA examples, plus 2,000 validation facts from disjoint worlds and entities. Question-template families must also be separated. A final world is generated only after selection is locked.

Start with one fact and eight prefix tokens; then four facts and 32 tokens through the shared projector. Decoder training uses:

| Setting | Initial value |
| --- | --- |
| Microbatch | 1 |
| Accumulation | 16 |
| Maximum sequence | 512 tokens |
| Pilot budget | 800 optimizer updates |
| Finalist cap | 3,000 updates |
| Validation | Every 200 updates |
| Early stopping | Three validation evaluations without improvement |

At this effective batch, 800 updates expose 12,800 QA presentations and 3,000 expose 48,000. The cap is less than one complete 50,000-example pass if sampling without repetition. This is an explicit feasibility budget; failure under it does not prove that the interface is unlearnable with more optimization.

The protocol proposes AdamW, learning rate \(10^{-4}\), weight decay 0.01, gradient clipping 1.0, and 5% warm-up. These are starting choices, not established optima. Use a small shared validation search if necessary and disclose all trials.

Supervise answer tokens only unless an explicitly matched auxiliary task is enabled. Include the matched-supervision text baseline when claiming a latent advantage. Freeze every selected component before stream evaluation. Use greedy decoding initially, thinking disabled, and maximum 16 new tokens for direct answers or 32 for two-hop answers. Audit answer truncation.

## 7. E3–E5: expand only after a decisive result

E3 runs 1,000 initial facts followed by ten 1,000-event episodes: 750 inserts, 200 replacements, and 50 retractions each. Protect 200 original facts. Keep vectors and metadata on the CPU; move only retrieved evidence to the GPU. Evaluate oracle evidence first, then matched retrieval at \(k=1,4,8\).

E4 begins with a 300-anchor drift map, retaining the original reader. Only then consider 10, 30, 100, and 1,000 anchors, orthogonal versus ridge maps, and full reencoding. Record encoder versions for cached facts and the policy for old mapped vectors.

E5 is external validation, not an automatic next step. The initial [OAKS](https://github.com/kaistAI/OAKS) plan uses ten complete streams and their first twenty chronological chunks. Preserve official time-indexed answers and label the subset clearly. [MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) provides the later factual-consolidation setting. Optional LoRA internalization is a distinct experiment evaluated with external memory absent.

Use one seed for screening and five independent worlds/seeds only for finalists. Avoid the full Cartesian product of models, objectives, prefix sizes, anchor counts, and stream variants.

## 8. Recover deliberately and preserve the evidence

| Problem | Sensible recovery |
| --- | --- |
| GPU out of memory | Remove unused models/optimizers; inspect live allocations; enable checkpointing; use the declared batch fallback |
| Host RAM grows | Reduce duplicated workers/caches; memory-map features; stream records |
| Reader loss does not improve | Revisit the 32-fact overfit, gradient flow, labels, and prefix masks |
| Gold text works but latents fail | Inspect exact probes and prefix capacity before adding retrieval |
| Encoder length is exceeded | Split evidence explicitly or regenerate a valid shorter view; never truncate decisive fields |
| FP32 and BF16 alter conclusions | Report the discrepancy and retain the precision audit |
| Smaller model works but main model does not fit | Report the smaller-model result separately; do not claim main-model feasibility |

Quantization, CPU offload, or shorter contexts can be useful later, but each changes the measured system. Apply changes consistently, record their cost, and keep original failures. Measure cold ingestion separately from warm querying, and amortize bootstrap training, writes, map refits, and reindexing over a declared number of queries.

Retain configuration hashes, dependency pins, checkpoints, data manifests, mutation logs, predictions, retrieved record IDs, timing samples, memory measurements, and all failed runs. The first useful deliverable is an interpretable E1/E2 result. Stop expanding when the remaining uncertainty has been resolved, even when the result is that JEPA offers no advantage under the tested conditions.
