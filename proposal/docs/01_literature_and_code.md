# Literature and code: what supports the experiment

**Review cutoff: 5 December 2026.** This chapter accompanies the experimental protocol for a machine with 12 GB of GPU memory and 32 GB of system RAM. It distinguishes published evidence, inspected implementations, and our proposed tests. No referenced training recipe was executed, no checkpoint compatibility was tested, and no published score was independently reproduced during this review.

## 1. The question that remains open

The useful research question is whether independently learned representations can provide a stable, inexpensive interface through which a frozen language model uses newly acquired facts. It has two parts: transmitting factual information faithfully, and preserving the interface when the encoder changes. A system can succeed at the first without exhibiting the second.

External latent memory is already substantial prior art. Therefore, a demonstration that a language model answers a question after receiving a new memory vector would establish feasibility, but would not identify a contribution from JEPA or platonic alignment. Our proposed comparisons must isolate that contribution through matched objectives, explicit information tests, and controlled encoder changes.

The evidence below motivated the protocol. Dates identify the paper or venue separately from later revisions and announcements. Where an exact revision date was not established in the review, none is inferred.

## 2. Evidence matrix: foundations and alignment

| Work and verified chronology | What the reviewed evidence establishes | What it does not establish | Release status |
| --- | --- | --- | --- |
| **Platonic Representation Hypothesis**, ICML 2024 | Motivates convergence in representational similarity across models and modalities, with limitations concerning modality-specific information. | A universal shared coordinate system, exact factual equivalence, or continual acquisition of arbitrary new bindings. | Official research code available. [Paper](https://proceedings.mlr.press/v235/huh24a.html) · [Project](https://phillipi.github.io/prh/) · [Code](https://github.com/minyoungg/platonic-rep) |
| **Proving and Improving the Platonic Representation Hypothesis with JEPAs**, October 2026 | Gives a conditional account of alignment through shared views and supplies corresponding empirical machinery. | Unconditional alignment for arbitrary encoders, views, or information absent from one modality. | Official theory checks, training and evaluation implementation available; complete reproduction exceeds the proposed pilot. [Paper](https://arxiv.org/html/2610.39302v1) · [Code](https://github.com/galilai-group/prh-proof) |
| **Platonic Reasoning**, 30 November 2026 | Connects a frozen modality encoder to language through alignment, with text-retrieval and trained embedding-reader routes. | Continual factual learning, replacement of a large reasoner by the small JEPA, or a guaranteed end-to-end speed improvement. | Official source and application bundles available. Released-map pair budgets differ from the headline experiment. [Paper](https://arxiv.org/html/2611.41696v1) · [Code](https://github.com/galilai-group/platonic-reasoning) |
| **Revisiting the Platonic Representation Hypothesis: An Aristotelian View**, ICML 2026 | Motivates null calibration of similarity metrics and a distinction between local neighbourhood agreement and broader geometric claims. | That an improved similarity score necessarily improves factual decoding or reasoning. | Official calibration code available. [Proceedings](https://proceedings.mlr.press/v306/groger26a.html) · [Code](https://github.com/mlbio-epfl/Aristotelian) |

### Consequence for our design

Treat geometry as an explanatory measurement, not the success criterion. The primary evidence must be correct answers about held-out facts. We should ask whether a fitted map restores those answers, whether an ordinary representation works equally well, and whether performance survives changes to the information that the answer depends on.

A ten-anchor map also needs an identification analysis. With ten centred observations, the observed design rank is at most nine. Its performance outside the observed subspace depends on assumptions or regularization. This elementary rank constraint is independent of any paper's terminology and is why the protocol records spectra, effective ranks, anchor budgets, and held-out functional performance.

## 3. Evidence matrix: memory and learning mechanisms

| Work and verified chronology | Relevant demonstration and boundary | Code, checkpoints, and practical status |
| --- | --- | --- |
| **MEMORILLA**, first submitted 15 October 2026; revised in November | A frozen encoder stores document embeddings; a trained module produces query-dependent tokens for a frozen decoder. Fine details can be lost, and cross-family/modality transfer remains untested. | Official source and memory checkpoints exist. Published recipes use Qwen3-Embedding-4B and Qwen3-8B. Adaptation is required for our budget. [Paper](https://arxiv.org/html/2610.21375v3) · [Project](https://memory.stanford.edu/) · [Code](https://github.com/snap-stanford/memorilla) |
| **Mixture-of-Memories**, 18 October 2026 | Separates writable explicit memory from routed neural memories. Its update demonstration uses 200 new QA pairs queried with their writing questions; this is weaker than unseen-paraphrase or compositional acquisition. | No official implementation verified. The unrelated `OpenSparseLLMs/MoM` repository must not be substituted. [Paper](https://arxiv.org/html/2610.25425v1) |
| **TIMA**, 26 November 2026 | Updates an Internalizer and a bank of experience modules for a frozen agent. It principally studies procedural experience; its limitations acknowledge residual forgetting and reinforcement of confident errors. | No usable official implementation verified. A repository name or placeholder is insufficient evidence of release. [Paper](https://arxiv.org/html/2611.35707v1) |
| **δ-mem**, May 2026; revised 28 September | Adds an online associative state to a frozen backbone. Its compact state approximates historical context; it should not be treated as an unlimited exact-fact store. | Official train/eval implementation and a Qwen3-4B adapter exist. Qwen3-4B/8B and SmolLM3-3B are documented targets. [Paper](https://arxiv.org/abs/2605.12357) · [Code](https://github.com/declare-lab/delta-Mem) |
| **LLM-JEPA**, September 2025; revised October 2025; ICLR 2026 | Adds predictive representation alignment to language training. It is an objective reference, not a demonstration of independent factual writes into a frozen reader. | Official source includes LoRA, objective ablations, and compute-matched options. The former `rbalestr-lab` location is now `galilai-group`. [Paper](https://arxiv.org/abs/2509.14252) · [Code](https://github.com/galilai-group/llm-jepa) |
| **Cartridges**, June 2025 | Learns compact KV caches for a corpus through synthetic self-study and distillation. New corpora involve optimization, unlike an immediate embedding-store write. | Official synthesis, training, and serving code exists. Checkpoint publication is not assumed from the availability of that code. [Paper](https://arxiv.org/abs/2506.06266) · [Code](https://github.com/HazyResearch/cartridges) |
| **Language Models Need Sleep**, 2 June 2026; revised 10 July; Google announcement 27 October | Studies consolidation into slower parametric memory through expanded capacity, distillation, replay, and synthetic practice. It is a different update regime from a frozen external-memory reader. | No official implementation verified. Third-party reproductions are not official releases. [Paper](https://arxiv.org/abs/2606.03979) · [Announcement](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/) |
| **Can a Language Model Learn Facts Continually in Its Weights?**, July 2026; revised October | Motivates separating successful training on factual statements from flexible use and interference during continual updates. | Used to inform evaluation, not claimed as a local reproduction. [Paper](https://arxiv.org/abs/2607.11020) |

### What makes the comparisons fair

The proposed benchmark distinguishes three changing objects: stored records, the representation encoder, and the language model's parameters. Comparisons should state which object changes. An expanding vector store and a fixed-size recurrent state should have separate capacity accounting. A learned per-corpus cache should include its optimization cost. A weight-editing method should be evaluated with external evidence removed when claiming parametric acquisition.

For all methods, record information available at training, writing, calibration, and answering. A matched comparison means matching the evidence and relevant resource budget, not simply attaching different method names to the same nominal decoder. It also requires a meaningful ordinary-embedding baseline and a text baseline with correct support.

## 4. Evidence matrix: changing facts and diagnostic benchmarks

| Work and chronology | Useful evidence or evaluation surface | Availability and limits |
| --- | --- | --- |
| **OAKS**, ACL 2026 | Presents continually changing facts in sequential chunks with time-indexed answers. OAKS-BABI and OAKS-Novel support measuring repeated corrections and state tracking. | Official code and separately hosted data are available. Our restricted-stream pilot is not the full published benchmark. [Paper](https://aclanthology.org/2026.acl-long.1956/) · [Code](https://github.com/kaistAI/OAKS) · [Data](https://github.com/adobe-research/OAKS) |
| **MemoryAgentBench**, initially July 2025; ICLR 2026 | Evaluates memory through incremental interactions, including conflict handling. | Official repository and dataset exist. Correct latest-value answers do not establish that obsolete content was physically erased. [Code](https://github.com/HUST-AI-HYZ/MemoryAgentBench) · [Dataset](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/blob/main/README.md) |
| **When Retrieval Is Not Enough: Obsolete Facts in Agent Memory**, 26 October 2026 | Shows why finding the newest evidence and using it must be measured separately. Its controlled intervention compares obsolete competing information with unrelated evidence. | Use the diagnostic logic without claiming an independent reproduction of its scores. [Paper](https://arxiv.org/abs/2610.36308) |

For our controlled worlds, score current values, historical values, retractions, and unknown entities separately. Preserve the same correct supporting record when changing distractors. This makes the causal question concrete: did the answer fail because support was missing, because its representation lost a detail, or because the reader followed competing evidence?

The event log provides exact ground truth. An LLM judge is unnecessary for fixed-format numbers, units, identifiers, and version selection. Temporal correctness should be computed from the declared validity rules rather than from whichever wording the model finds most plausible.

## 5. Source files worth reading before implementation

These are inspected entry points or files identified in the existing protocol. Availability does not imply compatibility with the proposed environment.

| Source | Why it matters for this implementation |
| --- | --- |
| [Platonic Reasoning usage guide](https://github.com/galilai-group/platonic-reasoning/blob/main/docs/USAGE.md) and [captioner.py](https://github.com/galilai-group/platonic-reasoning/blob/main/platonic_reasoning/captioner.py) | Establish the actual loading and inference path. Retrieve only the intended encoder, rather than automatically constructing the complete application. |
| [Released text_jepa directory](https://huggingface.co/galilai-group/platonic-captioner-photo/tree/main/text_jepa) | Supplies the encoder component for checkpoint screening. Use its shipped tokenizer and the documented representation extraction. |
| [Platonic LeJEPA wrapper](https://github.com/galilai-group/platonic-reasoning/blob/main/platonic/lejepa.py) and [underlying loss](https://github.com/galilai-group/stable-pretraining/blob/main/stable_pretraining/methods/lejepa.py) | Check what views enter the loss. Our controlled experiment explicitly disables local crops that could remove factual fields. |
| [MEMORILLA memory.py](https://github.com/snap-stanford/memorilla/blob/main/memorilla/memory.py), [llm.py](https://github.com/snap-stanford/memorilla/blob/main/memorilla/llm.py), and [train.py](https://github.com/snap-stanford/memorilla/blob/main/train.py) | Show slot attention, embedding injection, and decoder freezing. Freezing parameters still permits gradients through the decoder to its memory inputs. |
| [LLM-JEPA finetune.py](https://github.com/galilai-group/llm-jepa/blob/main/finetune.py) and repository README | Provide objective ablations, LoRA configuration, and equal-compute controls worth adapting to the common encoder experiment. |
| [δ-mem README](https://github.com/declare-lab/delta-Mem) | Documents adapter loading and runtime memory operations. These adapters cannot be treated as ordinary merged LoRA weights. |
| [Cartridges README](https://github.com/HazyResearch/cartridges) | Documents synthesis, context distillation, and serving dependencies; useful when budgeting a later per-corpus optimization baseline. |

The inspected `captioner.py` had Git blob SHA `097e84d2bee4d31524c6052e5f32eead2566ddf5`; MEMORILLA's `memory.py` had blob SHA `2815cc70168b4ccf2b94c4af0f2d718f256d15bc`. These identify file contents, not repository commits. Resolve full repository and model revisions before running anything.

## 6. Practical adaptation for the available machine

Start with the protocol's small decoder, cached encoder outputs, and a per-fact projector. This is a deliberately constrained experiment: it allows the representation and reading stages to be inspected independently. Implement the query-conditioned multi-record reader only after individual facts can be transmitted.

Keep the store on the CPU and move selected vectors to the GPU. Encode and train in separate phases. Use short sequences, microbatch one, measured accumulation, and ordinary supported attention kernels before introducing optional optimizations. Treat every memory estimate as a planning calculation until the real workload is profiled.

Do not silently replace a released system's decoder or encoder while reporting its published method as reproduced. Label the result an adaptation and document the changed widths, token budgets, objectives, initialization, and training data. The same applies when removing distributed-training assumptions or introducing activation checkpointing.

The strongest initial conclusion may be negative: if correct text support works while latent support cannot preserve an unseen identifier, a costly continual-learning campaign would not resolve the missing information. Conversely, success with ordinary embeddings would justify the interface while leaving the JEPA-specific claim open.

## 7. Watch list and verification boundaries

**ER-JEPA**, [arXiv:2609.36952](https://arxiv.org/abs/2609.36952), and **BiSpace**, [arXiv:2611.25861](https://arxiv.org/abs/2611.25861), surfaced in the literature search. Primary abstract records were found, but reliable primary full-text access and official implementation availability were not established. This package makes no quantitative claims from them and does not rely on secondary summaries for their experimental results.

Other inspected context includes [TokenMem](https://arxiv.org/html/2607.22625v1), whose anonymous code link was not verified as readable, and [Platonic Task Arithmetic](https://github.com/jhpark-ai/Platonic-Task-Arithmetic), an adjacent functional-transfer reference. Neither is required to complete the first experiment.

Before a later reproduction, repeat release checks, pin exact revisions, inspect licenses and dependency requirements, and record deviations. A paper, an implementation, a checkpoint, and a successfully reproduced experiment are four different evidence levels. Keeping those levels explicit is part of the scientific result.
