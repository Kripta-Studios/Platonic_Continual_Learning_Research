# Platonic representations for continual factual learning

**Complete research and experimental-design package**  
Prepared for Álvaro Schwiedop Souto · 5 December 2026  
Target hardware: RTX 5070 Ti Laptop GPU, 12 GB VRAM, 32 GB RAM

## What this package contains

This package collects the literature review, code audit, proposed architecture, first experiments, evaluation design and hardware plan discussed in the conversation. The central question is whether a small frozen language model can use newly added facts through a compact latent interface, and whether JEPA or alignment makes that interface more useful than ordinary embeddings and retrieval.

The documents distinguish three claims: persistent knowledge in an external memory, adaptation of its encoder, and acquisition in the language model's own parameters. Those claims require different experiments. The first proposed study measures the external-memory system; later stages test whether alignment preserves compatibility as its encoder changes.

**This is a research proposal and implementation blueprint. No experiments have been run, no model results are included, and this archive is not an implemented training framework.** Numerical training settings are proposed budgets; memory arithmetic is identified as a calculation. Original papers, public repositories and checkpoints are linked rather than bundled.

## Start here

For one complete account, read [the full research protocol](docs/00_research_protocol.md). It preserves the standalone report from the conversation, including its bibliography and encoder-loading sketch.

For a more gradual explanation, use the following reading order:

| File | What it explains |
| --- | --- |
| [Literature and code](docs/01_literature_and_code.md) | What the closest work demonstrates, what remains unproven, and which implementations are actually available. |
| [Architecture and hypotheses](docs/02_architecture_and_hypotheses.md) | The conceptual distinction between alignment and factual memory; the reader, objectives, exact-data channel and stable reference space. |
| [Data and experiments](docs/03_data_and_experiments.md) | How to generate valid new facts, define updates and build an experiment that isolates the source of success or failure. |
| [Evaluation and interpretation](docs/04_evaluation_and_interpretation.md) | Metrics, uncertainty, independence, failure analysis and the conclusions each result can support. |
| [Hardware and runbook](docs/05_hardware_and_runbook.md) | How to fit the first study on the stated machine, profile it and sequence the runs. |
| [Implementation and reproducibility](docs/06_implementation_and_reproducibility.md) | Proposed module boundaries, saved state, data contracts, leakage controls and evidence to retain. |

## Configuration and templates

- [Experiment specification](config/experiment_spec.yaml): a machine-readable design, including model choices, dimensions, data sizes, comparisons, gates and provenance.
- [Run manifest template](templates/run_manifest.yaml): fields to fill before and after each actual run.
- [Prediction record template](templates/prediction_record.json): an example evaluation-output contract with unmeasured values left null.
- [Experiment matrix](templates/experiment_matrix.csv): the minimal staged comparison plan.
- [Source index](references/sources.csv): papers, repositories and implementation references linked in the complete protocol.
- [Package manifest](MANIFEST.json): file sizes and hashes.
- [Checksums](SHA256SUMS.txt): checksums for the documentation, specifications and templates.

The templates are intentionally incomplete where a future run must supply a real checkpoint revision, measured time or observed result. A null result field is not a reported failure or score.

## The first milestone

The first worthwhile result is a clean answer to two questions:

1. Can the representation preserve accessible exact values for unseen entities?
2. Can a bootstrap-trained reader transmit those values into correct answers from a frozen LLM?

Give the system the correct evidence before testing retrieval. If it cannot use one correct latent fact, a larger memory stream will mostly make diagnosis harder.

After that, test inserts, replacements and retractions, and only then update the encoder. The strongest potential alignment result is recovery of held-out factual performance after an encoder update using a small calibration set and the original frozen reader.

## Decisions already made

The main decoder is Qwen3-1.7B in BF16, with Qwen3-0.6B for plumbing. The released JEPA is screened separately from causal objective comparisons. The latter start from identical BERT weights and compare contrastive and LeJEPA objectives on the same fact-preserving views.

Each fact has two complete global views and no cropped local views. Bootstrap facts, validation facts and final worlds are separate. The reader is frozen before final factual insertion. A hybrid that receives exact text payloads must be compared against an ordinary system receiving the identical payload.

The principal outcome is exact factual behaviour. Geometry and token compression are diagnostic measurements, not substitutes for correct answers or measured end-to-end cost.

## How to use this as a project handoff

Begin by implementing the event store, generator and exact scorer. Then establish the no-evidence and oracle-text baselines. Only after these work should the latent projector and JEPA comparisons be added.

Use the YAML as a design reference rather than passing it to a nonexistent training command. The implementation chapter proposes module names and interfaces, but those modules are not included. Resolve dependency and model revisions during the hardware smoke test, then preserve them in the run manifest.

The complete protocol is the main specification. The expanded chapters explain and operationalize it. If implementation reveals a genuine conflict or missing choice, record a protocol amendment before examining final-test outcomes.

## Evidence status

Literature and source-code observations refer to the review completed for this conversation, through 5 December 2026. A repository being public does not mean its current main branch has been executed locally. An unavailable implementation is recorded as not verified rather than asserted not to exist.

No publication claim, general-intelligence claim, or guarantee of faster inference follows from this proposal. Its purpose is to make the first experiments informative enough to decide what to pursue next.

