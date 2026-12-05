# Platonic representations for continual factual learning

## Research review and first experimental protocol

**Prepared for Álvaro Schwiedop Souto · 5 December 2026**  
**Target machine:** NVIDIA RTX 5070 Ti with 12 GB VRAM and 32 GB system RAM.  
**Status:** literature and source-code review; proposed experiments. No training runs, checkpoint compatibility tests, or GPU measurements have been performed for this report.

## 1. Recommendation

Investigate whether a stable latent interface lets a small, frozen language model use newly added facts accurately, survive memory updates, and keep working when its knowledge encoder changes.

The most promising contribution would be evidence that fact-preserving JEPA training improves that interface over ordinary embeddings, contrastive training, and text retrieval under comparable budgets. A frozen LLM with an external memory is already established prior art. A successful demonstration of memory insertion alone would not establish a new continual-learning method or a solution to forgetting in the LLM's weights.

The initial scientific question is deliberately narrower:

> After training the reader on one set of worlds, can we insert previously unseen factual bindings into a separate memory, then answer new questions accurately without updating the reader or the LLM?

A second question tests the platonic component:

> When an encoder changes, can a small calibration set restore a previously trained reader's ability to use its outputs, including exact details and facts never used in calibration?

Keep these questions separate. The first can succeed without platonic alignment. The second can fail even when ordinary memory retrieval works well.

## 2. What the current evidence establishes

The following is a selective review of work directly affecting this design. It is not a claim that no other relevant method exists.

| Work | Evidence relevant to this study | Code and reproduction status |
| --- | --- | --- |
| Platonic Representation Hypothesis, ICML 2024 [1] | Motivates shared similarity structure; does not guarantee every modality preserves identical information. | Official research code available. |
| Proving and Improving the PRH with JEPAs, October 2026 [2] | Provides a conditional account of alignment through shared views. | Official theory checks, training and evaluation code available. Full reproduction is much larger than this pilot. |
| Platonic Reasoning, 30 November 2026 [3] | Has both text retrieval and trained embedding-reader routes. Its headline result should not be read as continual factual acquisition. | Official application bundles and source available [4]; released maps use different pair budgets from the headline experiment. |
| Revisiting the PRH: An Aristotelian View, ICML 2026 [5] | Shows why raw similarity scores need null calibration and why local agreement deserves separate measurement. | Official calibration implementation available. |
| Memorilla, October 2026, revised November [6] | Closest latent-memory reference; a frozen reader consumes query-dependent memory tokens. | Real code/checkpoints [7]; published recipes are substantially larger than the local plan. |
| Mixture-of-Memories, 18 October 2026 [8] | Separates writable explicit memory from routed neural memories. | No official implementation verified in this review. |
| TIMA, 26 November 2026 [9] | Online latent experience internalization; principally procedural, with residual forgetting acknowledged. | No usable official implementation verified. |
| δ-mem, May 2026, revised September [10] | Compact online associative state attached to a frozen backbone. | Official implementation and adapter release available [11]; memory capacity differs from an expanding store. |
| LLM-JEPA, 2025 / ICLR 2026 [12] | Useful objective and compute-control reference, rather than a frozen-memory solution. | Official training code includes LoRA and compute-matched options. |
| Can a Language Model Learn Facts Continually in Its Weights?, July 2026, revised October [13] | Motivates evaluating flexible use and interference separately from successful training on statements. | Used here for experimental design, not as a claimed local reproduction. |
| OAKS, ACL 2026 [14] | Continually changing facts with time-indexed answers. | Official code and separately hosted data available. |
| When Retrieval Is Not Enough, October 2026 [15] | Distinguishes finding the newest evidence from actually using it when stale evidence competes. | Use its intervention as a diagnostic; MemoryAgentBench itself has official code [16]. |

Other relevant mechanisms include learned KV memories such as Cartridges [17], parametric consolidation in Sleep [18], dedicated injection in TokenMem [19], and cross-model functional transfer in Platonic Task Arithmetic [20]. These help delimit the research question; reproducing all of them would make the first study unnecessarily large.

ER-JEPA and BiSpace also surfaced in the search. Their primary full texts could not be retrieved reliably during this review, and implementation availability was not established. They are follow-up reading, not foundations for quantitative claims in this protocol.

### A necessary correction to the earlier discussion

The 109M-versus-large-LLM comparison concerns representation alignment. It does not show that a 109M model replaces a large reasoner. The strongest simulation result uses text descriptions supplied to a large reader; the paper also contains more restrictive controls. Therefore, smaller, faster and more intelligent is a hypothesis to measure, not a result to inherit. [3]

## 3. Define what “learning” means

| Regime | State that changes | What success establishes |
| --- | --- | --- |
| External acquisition | Stored records, embeddings and indexes | The complete system can use persistent new information. |
| Representation adaptation | Encoder and possibly its map | The interface can improve or remain compatible as its representation changes. |
| Parametric acquisition | LLM weights or a weight adapter | Information becomes usable through updated parameters. |

In the main experiment, the LLM, reader and encoder are frozen during the stream. Memory is reloaded in a fresh process for evaluation. This tests persistent system knowledge, rather than information lingering in a conversational KV cache.

A frozen LLM cannot infer an arbitrary randomly assigned serial code from representation geometry alone. That code must enter through memory, a prompt, or parameter changes. If an encoder omits a detail, aligning its output cannot recreate the missing evidence. These are constraints on the proposed mechanism.

## 4. Local model and resource plan

### Models

- Smoke-test decoder: Qwen/Qwen3-0.6B.
- Main decoder: Qwen/Qwen3-1.7B, BF16, frozen, thinking disabled.
- Released JEPA screening encoder: only the text_jepa directory of galilai-group/platonic-captioner-photo.
- Practical embedding baseline: sentence-transformers/all-mpnet-base-v2.
- Controlled objective ablations: one common pretrained BERT-base-uncased initialization, with the same tokenizer, architecture, sequence length, views and training facts across arms.
- Optional later replication: another small decoder family; fit its reader only on bootstrap data and account for that training.

Qwen3-1.7B has hidden width 2,048 and 28 layers according to its official configuration. Its nominal BF16 parameter storage is approximately 3.4 GB in decimal units. This is not a peak-VRAM prediction. [21]

Do not load the complete photo-captioner application to obtain its small encoder. The actual loader constructs additional large components. Download only the encoder subdirectory. Likewise, Memorilla's released reader is tied to its published encoder/decoder configuration; it cannot be assumed to work when attached unchanged to Qwen3-1.7B. [4,7]

### Planning limits

| Resource | Initial policy |
| --- | --- |
| VRAM | Aim below 10.5 GiB peak reserved; measure actual available memory first. |
| Host RAM | Aim below 24 GiB process RSS; memory-map feature arrays and avoid duplicated worker caches. |
| Decoder sequence | 512 tokens for training; expand only after a measured need. |
| Microbatch | 1 initially; increase to 2 only if profiling supports it. |
| Gradient accumulation | 16 decoder microbatches per optimizer update. |
| Stored facts | CPU-resident vectors and metadata; send only retrieved records to GPU. |
| Encoder/decoder training | Sequential phases with cached embeddings, not simultaneous full training. |
| Precision | FP32 encoder audit, then checked BF16; no quantization in the first causal comparison. |
| Attention | PyTorch SDPA initially; custom kernels are optional optimizations. |

Use a current PyTorch CUDA build supporting this Blackwell device. Official PyTorch documentation recommends CUDA 13.0+ wheels for newer Blackwell hardware. Record the working driver, PyTorch, CUDA runtime and dependency versions after the smoke test; old repository install examples are not a compatibility guarantee. [22]

If running Windows, prefer a supported Linux/WSL2 environment when dependencies require it. This is an implementation choice, not a requirement to reinstall an already working environment.

No GPU-hours prediction is asserted here. A laptop GPU's power limit, cooling, attention kernel and sequence lengths materially affect throughput. Project complete run time from measured steps and query latency.

## 5. Architecture to test

### A. Keep retrieval and factual representation independently measurable

For each stored record, maintain:

    record_id
    entity_id
    relation
    canonical_value
    unit
    polarity
    valid_from
    valid_to
    observed_at
    operation
    source_id
    original_text
    retrieval_key
    latent_value
    encoder_version

These fields serve the memory manager and evaluator. They are not all automatically exposed to the language model. In the pure-latent condition, value-bearing metadata and original text must not reach the decoder.

Initially use an ordinary, frozen retrieval encoder for every latent-reader arm. This controls retrieval while comparing how the same evidence is represented. Test JEPA as the retrieval encoder separately.

The pipeline is:

1. Validate and version the incoming record.
2. Encode it and store its latent value.
3. Retrieve candidate record IDs for a question.
4. Apply the declared temporal policy.
5. Turn selected latent values into decoder embeddings.
6. Generate and score the answer.

### B. Minimal reader

For a 768-dimensional latent z, use a small projector:

    Linear(768, 512)
    GELU
    Linear(512, 8 * 2048)
    reshape to 8 decoder input embeddings

With biases, this has 8,798,720 trainable parameters. This is an arithmetic calculation from the specified layer widths, not a published performance result.

Start with one fact and eight prefix tokens. Then use four facts and 32 tokens, keeping the per-record projection shared. Include four and sixteen tokens per fact only as targeted capacity ablations.

Train the projector on bootstrap facts and QA, then freeze it before creating the final stream. The decoder receives the question as text and the evidence through these embeddings.

For training, freeze the decoder's parameters, but retain autograd through its forward pass. Wrapping that pass in no_grad would prevent the answer loss from teaching the projector. Activation checkpointing may still be necessary.

### C. Optional compact multi-record reader

After the per-fact interface works, test a small query-conditioned cross-attention reader producing a fixed 16-token output from several fact vectors. Memorilla is the architectural reference. This introduces an additional information bottleneck and must be compared against the per-fact interface, rather than silently replacing it.

### D. Practical hybrid

Add exact textual payloads for names, numbers, units and dates while using latent context for other information. This may be the best engineering result.

The essential control uses an ordinary encoder and the identical payload. If both succeed equally, the exact-data channel deserves the credit. Randomize or remove the latent component to measure its incremental contribution.

### E. Stable coordinates

If the encoder later changes from E0 to Et, fit a map At so that:

    At(Et(anchor_text)) approximates E0(anchor_text)

Keep the original reader fixed. The map uses identical anchor texts passed through both encoders; these are computational correspondences even when they require no human labels. Describe them accurately and count their size.

## 6. Data design

### Bootstrap and validation

- 20,000 bootstrap facts and approximately 50,000 generated QA examples.
- 2,000 validation facts from disjoint entities/worlds.
- Training and validation use different question-template families.
- Every paraphrase and every version of one entity stays inside its assigned split.
- Freeze checkpoint selection, normalization, PCA, thresholds and other tuning before final evaluation.
- Create the final randomly assigned world after selecting the reader. Record the generator version and seeds.

The bootstrap should include the operations the system is expected to execute: insertion, temporal selection, abstention and two-hop composition. It must not include the final entities, bindings, or full novel strings.

### Two distinct novelty tests

**Novel binding:** the output vocabulary is familiar, but its assignment to a new entity is random.

**Novel string:** the answer is a fresh string, such as a six-character code, absent from bootstrap. Its characters remain representable by the tokenizer.

Do not combine these into one number. The second is a much stronger test of information transmission.

### Fact families

1. Categorical attributes with random assignments.
2. Integers and fixed-format decimals.
3. Nonce identifiers and six-character codes.
4. Directed relations, with role-swapped counterexamples.
5. Negation or explicit exclusion.
6. Units and quantities.
7. Effective dates and successive versions.
8. Two-hop relations over generated graphs.

Use lower-case identifiers because the released JEPA uses an uncased tokenizer. Ensure that no entity name encodes its answer or class. Avoid uppercase-only distinctions, substring clues, filename leakage and predictable allocation patterns.

Example generated events:

    t=3: device norel_17 has rated voltage 23 volts.
    t=5: device norel_17 has rated voltage 47 volts.
    t=7: the rated-voltage record for norel_17 is retracted.

At t=6, the current answer is 47 volts, the as-of-t=4 answer is 23 volts, and an unknown device requires abstention. At t=8, the current value is unknown under the declared retraction policy.

These are deliberately invented examples, not engineering advice.

### View generation

Fact-preserving positive views must preserve subject, relation direction, value, units, polarity and time. Only wording or sentence order may vary.

Use a deterministic grammar for the first study, so the generator can validate equivalence exactly. In a separate lossy-view arm, remove the decisive detail deliberately and measure the resulting failure. Never label that arm fact-preserving.

Configure exactly two complete global views per fact and zero local views. Disable downstream span crops, token masking or random deletion that could remove a validated factual field. Count the resulting two sequences per fact when measuring memory. Repository defaults with extra cropped local views would test a different objective and resource budget.

Use the global-only LeJEPA wrapper. Construct hard-negative records inside the same declared batch budget for both trained objectives; the contrastive objective uses them as negatives, while JEPA receives the same underlying records and positive views. Record any extra forward passes or negative mining cost rather than silently giving one arm more data.

If using an LLM to write paraphrases later, generate them offline, validate every field programmatically, report rejection rates and include generation cost. New evaluation questions must not be used to select training views.

### Main stream

Begin with 1,000 initial facts, then ten episodes of 1,000 mutations:

- 750 insertions.
- 200 replacements of an existing value.
- 50 retractions.

Protect a cohort of 200 initial facts from intentional mutation for a stable retention measurement. Bootstrap subjects and stream subjects are disjoint. Ensure enough unique subjects for the final primary endpoint.

Maintain an append-only event log and a separate active-state view. The default chronological regime sets observed_at equal to valid_from. Delayed observations and retroactive corrections are a later extension.

Two-hop examples must be generated from the executable graph and included only when their required evidence is available at the evaluation time. Both supporting facts count against the evidence budget.

## 7. P0 — Establish a working instrument

Run the following before a scientific comparison:

1. Verify device identity, available VRAM, BF16 operations and a representative attention backward pass.
2. Load only the intended model components.
3. Overfit a diagnostic set of 32 facts through the projector.
4. Check nonzero projector gradients and unchanged frozen decoder parameters.
5. Compare ordinary text and latent-prefix generation using the same prompt and parser.
6. Restart the process, reload the memory, and repeat deterministic answers.
7. Profile 100 representative training microbatches after warm-up.
8. Measure 100 short-answer queries and a separate two-hop set.

Do not interpret inability to overfit 32 examples as evidence against the hypothesis. First resolve token placement, attention masks, padding, causal labels, chat templates, train/eval modes and gradient flow.

Record peak allocated and reserved VRAM, total process RAM, microbatch time, tokens per second, thermal/power conditions, and whether CPU offload occurred.

**Gate:** do not launch the study until interface correctness is established and a single representative run fits the resource budget.

## 8. E1 — Does the encoder retain factual distinctions?

This is the cheapest important experiment.

### Released-model screen

Compare the released JEPA, all-mpnet-base-v2, and the common pretrained BERT baseline. Cache all representations. This is a practical comparison of available checkpoints, not a causal comparison of objectives.

Evaluate positive paraphrases against hard negatives that change exactly one detail:

- 23 versus 32.
- One code character.
- Owner and owned object swapped.
- Affirmation versus negation.
- Current versus obsolete date.
- Nearly identical entity IDs.
- The correct relation with another instance's value.

Measure retrieval ranks, positive-minus-hard-negative margins, and exact readout.

Use both a linear probe and a small nonlinear probe, trained only on bootstrap facts. The categorical probe tests held-out entities over seen categories; a character-level readout tests novel combinations of known characters. Do not expect a closed-label classifier to predict unseen labels.

A failed probe does not prove that no information exists in a vector. It does show that the tested reader cannot readily extract it.

### Controlled objective experiment

Start all arms from identical pretrained BERT weights:

| Arm | Objective and views |
| --- | --- |
| C0 | No encoder adaptation |
| C1 | Contrastive objective; fact-preserving views |
| J1 | LeJEPA; the identical fact-preserving views |
| Jbad | LeJEPA; deliberately lossy views, diagnostic only |
| C2, optional | C1 plus exact-value reconstruction |
| J2, optional | J1 plus the identical reconstruction head |

C2 is necessary if J2 is proposed: otherwise an apparent JEPA improvement could come from extra factual supervision.

Use the official LeJEPA implementation and record its actual dependency revision. Its implementation uses invariance plus SIGReg; replacing it with a different regularizer changes the method. The per-microbatch distribution statistics matter. Gradient accumulation alone does not give SIGReg the statistics of one larger batch. [23]

Initial encoder budget: 800 updates, true batch 64 if it fits, sequence length 64. If batch 32 is required, apply that change consistently and validate regularization. Screening uses one seed. Extend only promising comparisons.

Track effective rank, feature variance, null-calibrated neighbourhood agreement, and exact-task metrics separately. Fit means and dimension reductions on bootstrap data alone.

**Interpretation:** if the JEPA score rises while exact-value readout falls, the representation has reduced factual accessibility under the tested readouts; actual information erasure has not been established. If the released checkpoint fails but a matched fact-preserving version succeeds, that supports a view/objective adaptation result, not a claim about the released checkpoint.

## 9. E2 — Can a frozen decoder use new latent facts?

First remove retrieval uncertainty by supplying exactly the gold supporting records to every method.

### Core arms and conditional hybrid extension

- No evidence.
- Gold evidence as raw text.
- Gold evidence through the unchanged encoder and projector.
- Gold evidence through C1 and the same projector architecture.
- Gold evidence through J1 and the same projector architecture.

If the hybrid extension is enabled, include both exact payload plus ordinary encoder and exact payload plus JEPA. Neither hybrid is required for the initial pure-latent pilot.

Train each required projector on the same bootstrap QA, with the same training budget and seed policy. Give the text baseline the same question instruction and answer format. Include a text-side prefix or PEFT adapter trained on the same bootstrap QA, with a comparable trainable-parameter and tuning budget, whenever claiming an advantage over text reading. Freeze that adapter before the stream. Report both the untouched frozen-text baseline and this matched-supervision baseline; a gain over only the former does not isolate a latent-representation advantage.

Initial bridge budget: 800 updates, effective batch 16, maximum length 512. Validate every 200 updates. For finalists allow up to 3,000 updates with a declared stopping rule. Do not let one arm receive an open-ended tuning effort.

An initial optimizer choice is AdamW, learning rate 1e-4, weight decay 0.01, gradient clipping 1.0, and a 5% warm-up. These are proposed defaults, not established optima. Select from a small common validation grid if necessary and disclose all attempted settings.

Freeze the encoder, reader and decoder before evaluating stream facts. Generate short answers with thinking disabled and a fixed decode policy. Start with greedy decoding; report a separate, uniformly applied sampling sensitivity check if the model's preferred decoding policy matters.

### Counterfactual evidence interventions

For an identical question, compare:

1. Correct record.
2. Correct category and entity schema but wrong instance/value.
3. Correct latest record plus stale version.
4. Correct latest record plus an equally sized unrelated record.
5. Shuffled or zero latent vectors.
6. No evidence.

If changing the decisive memory value does not change the answer appropriately, the reader may be ignoring memory. Test this behaviour directly; embedding similarity cannot establish it.

### Gate and diagnosis

A useful screening rule is that pure-latent exact accuracy should be within ten percentage points of oracle-text accuracy on simple novel bindings before funding a long stream. Treat this as a budget decision, not a theorem.

Report novel-string performance even if it is poor. If raw text also fails, investigate decoder/task difficulty; if only the latent path fails, investigate representation and reader capacity. Increasing token count is a justified diagnostic, not permission to hide the original result.

## 10. E3 — Persistent memory, retrieval and temporal updates

Run the declared stream with all neural weights frozen. In this phase, new facts are written by encoding and storing records, not by optimizing against final questions.

Start with oracle retrieval, then replace it with actual retrieval. This produces a useful two-by-two comparison:

| Evidence selection | Text reader | Latent reader |
| --- | --- | --- |
| Gold records | Decoder ability given adequate evidence | Factual representation and interface ability |
| Retrieved records | Retrieval plus ordinary reading | Retrieval plus latent reading |

### Retrieval controls

- BM25 lexical retrieval.
- Ordinary dense retrieval.
- Hybrid lexical+dense retrieval if it improves validation.
- JEPA retrieval as a separate arm.
- An exact key lookup only as a structured-database ceiling.

Use the same temporal filters, candidate documents and top-k settings: 1, 4 and 8. For reader comparisons, share retrieved record IDs. For retriever comparisons, hold the reader fixed.

Version handling is a real component. Initially supply validated structured metadata from the synthetic generator equally to all methods. Clearly label this as a structured-ingestion assumption. In the unstructured follow-up, evaluate extraction separately; do not silently use gold facts for one system and raw paragraphs for another.

### Evaluation schedule

Use a predeclared 256-question diagnostic panel per episode, generated without observing model outputs, with balanced coverage of new facts, unchanged facts, replacements, historical queries, unknown/retracted facts and two-hop cases. Questions about new events change between episodes; a protected retention subset repeats across episodes.

At the end, use approximately 3,000 questions per world: 2,000 new direct factual bindings over distinct subject clusters, plus 1,000 diagnostic questions. Final sizes are subject to validation of the generator's actual cluster counts. Repeated paraphrases are not independent statistical observations.

Evaluate only facts available at that step. Keep a separate pre-insertion query control to verify that the future value cannot already be answered.

### Memory growth

For finalists, hold the queried facts fixed and add 1,000, 10,000 and 100,000 unrelated or near-duplicate distractors. Measure retrieval interference separately from intentional replacement.

Also test an explicit storage cap. An unbounded append-only system and a fixed-size compressed state solve different resource problems. Any eviction policy must be declared and its lost facts identified.

## 11. E4 — Does small-anchor alignment maintain the interface?

Only proceed if E2 establishes that the reader can use latent facts.

Create distribution shifts in separate development worlds: new terminology, changed sentence structures and increasing relation diversity. Use no final evaluation questions for adaptation.

At each episode compare:

1. Frozen E0 and its original reader.
2. Updated Et with the original reader, no correction.
3. Updated Et with a fitted map back to E0.
4. Updated Et with replay and a stability penalty, plus the same map.
5. Re-encoding all stored text, with appropriate correction, as an expensive reference.

The fifth arm is not a free fix: preserving source text, recomputing features and rebuilding indexes all have storage and compute costs.

For cached old embeddings, record their encoder version. A clean implementation can maintain all stored values in E0 coordinates by mapping each new vector at ingestion. If the map is later refitted, specify whether previous mapped vectors remain fixed or are recomputed. Evaluate those policies separately.

### Map identification

Fit orthogonal Procrustes and ridge regression on bootstrap anchors. Sweep 10, 30, 100, 300 and 1,000 anchors in a targeted subset, starting with 300.

With n centred observations, the observed design rank is at most n−1. Ten pairs therefore identify no more than nine observed directions; they do not determine an arbitrary 768-dimensional transformation. Report spectrum, rank, regularization and held-out performance.

Fit PCA or whitening only on training anchors. In low-anchor runs, test low-rank mapping and vary unsupported null-space completions. A good result supported by the observed subspace is more informative than a visually attractive full-dimensional fit.

Test both mapping on shared concepts and evaluation on new entities. For independently trained encoder transfer, distinguish different random seeds from genuinely different pretrained models. Shared initialization is a valid controlled experiment, but it does not demonstrate universal cross-model compatibility.

### Tests of the platonic mechanism

Use an independently trained or differently initialized encoder only after the within-encoder drift experiment succeeds. The reader remains frozen. Compare:

- Direct unaligned input.
- Linear aligned input.
- A more flexible supervised adapter.
- A newly trained reader as a labelled, expensive upper reference.

This establishes whether inexpensive alignment is competitive with simply retraining the interface. Count anchor selection, map fitting and any labels used throughout.

## 12. E5 — External benchmark and optional parametric study

### OAKS

Select a reproducible subset of complete OAKS-BABI streams; begin with ten streams and the first twenty chronological chunks, then expand only after the pilot. Preserve the provided time-indexed answers. Do not select streams according to which method wins.

The official benchmark operates on much larger contexts than the local decoder budget. Feed it through the memory pipeline, declare the restricted experiment, and do not compare a subset score directly with the published full benchmark leaderboard. [14]

OAKS-BABI's structured facts can support an initial ingestion-controlled experiment. A second run consumes only the raw chunks and measures extraction errors explicitly.

### MemoryAgentBench

Use FactConsolidation and the stale-versus-unrelated evidence intervention. Retain the newest fact in both conditions. This tests using retrieved updates, beyond retrieving them. [15,16]

### Optional internalization into parameters

For a smaller 1,000-fact development stream, compare LoRA-only training and LoRA plus a fixed-size replay buffer against the frozen-memory system. Use the same evidence and report training time, retained facts and general-task drift.

A JEPA-augmented parameter update is a separate arm and requires its own compute-matched control. Evaluate with memory absent to establish actual parametric acquisition. Do not infer this from answers generated while external memory is still supplied.

Larger consolidation methods should be deferred until the memory interface has demonstrated value.

## 13. Metrics

### Primary endpoints

For each stage choose one primary endpoint before the final test:

- E1: exact factual readout on held-out entities.
- E2: exact new-fact answer accuracy under gold evidence.
- E3: final new-fact accuracy, with unchanged-fact retention as a declared constraint.
- E4: recovery of E2 accuracy after an encoder update, at a fixed anchor budget.
- E5: the benchmark's official scoring, under the declared subset protocol.

### Supporting measurements

| Measurement | Definition or purpose |
| --- | --- |
| Exact match | Canonical answer string, with a predeclared numeric/unit normalization policy. |
| Obsolete-answer rate | Fraction of update queries answered using a superseded value. |
| Historical accuracy | Accuracy for explicit as-of queries. |
| False-answer rate | Unsupported answers on unknown or retracted facts. |
| Retention | Accuracy on the protected unchanged cohort after every episode. |
| Two-hop accuracy | Exact final answer requiring both specified records. |
| Evidence recall@k | Correct evidence retrieved; for two-hop, both required records. |
| Reading accuracy given evidence | Accuracy conditional on all gold support being retrieved; report alongside joint success. |
| Counterfactual responsiveness | Whether the answer changes appropriately after replacing the authoritative evidence value. |
| Selective accuracy | Accuracy versus answer coverage under a validation-chosen abstention rule. |
| Geometry | Calibrated neighbourhood agreement, effective rank and held-out mapping error. |
| Resource cost | GPU/RAM peaks, write time, query latency, disk/index bytes, calibration and reindex costs. |

For factual memory, do not rely on an LLM judge to decide whether 23 equals 32 or whether the date is current. The generator provides exact ground truth.

Let A(t,i) be accuracy after episode t on the unchanged evaluation cohort introduced in episode i. Report the full accuracy matrix and final forgetting as the mean of max over eligible earlier checkpoints minus final accuracy. Exclude intentionally replaced or retracted facts from this retention metric; score them under updates and abstention.

For a frozen-weights system, a decrease in retention is behavioural system interference. It is not evidence that the frozen weights were overwritten.

## 14. Statistics and decision rules

### Seeds and independence

- One seed for inexpensive screening.
- Five independently generated worlds and training seeds for the finalist comparison.
- Use matching worlds, questions and randomization across methods.
- Report every seed, not only mean and standard deviation.
- Cluster bootstrap by world and entity, retaining all versions and paraphrases of an entity together.
- With only five world-level replicates, interpret interval precision cautiously; report paired seed-level differences as well.

Use a paired, hierarchical bootstrap with 10,000 resamples for the final difference, plus a world-level robustness summary. Two-hop cases sharing entities should use connected-component or world-level clusters rather than pretending to be independent.

Do not claim that a particular sample count guarantees detection of a one-point improvement. Use pilot paired disagreement and between-world variance to estimate the necessary final sample size before unblinding test results.

### Proposed practical thresholds

These are design choices to preregister, not published standards:

- A JEPA-specific accuracy claim should show at least a three-percentage-point improvement over the strongest matched objective baseline, with the paired 95% interval excluding zero.
- A useful efficiency claim can instead show a lower confidence bound above −2 points for accuracy and measured median latency at most 75% of the baseline.
- Unchanged-fact degradation should remain within two points over the fixed stream, with its uncertainty reported.
- Evaluate numerics, identifiers, negation and time separately; aggregate success cannot conceal a serious failure in one critical slice.
- A drift-correction claim should recover most lost accuracy on held-out facts and beat no-correction at a fixed cost; geometry recovery alone is insufficient.

An equivalence-style conclusion requires an appropriately narrow confidence interval. A nonsignificant difference is not proof of equivalence.

Select one primary contrast. Treat remaining comparisons as secondary and either apply a declared multiple-comparison correction or label them exploratory.

## 15. Measure full cost

For N stored facts of width 768, BF16 latent storage is:

    N * 768 * 2 bytes

Thus 100,000 fact vectors occupy 153.6 MB decimal, before keys, metadata, source text and indexes. Eight expanded 2,048-dimensional prefix tokens per fact would instead occupy 3.28 GB for the same store. Keep compact vectors and generate prefixes when needed.

A short factual sentence may consume fewer bytes than its embedding. Latent tokens can reduce decoder prefill without reducing total storage.

Measure:

    amortized_cost_per_query =
        (bootstrap_training + encoding + writes + map_refits + reindexing) / queries
        + retrieval + latent_projection + decoder_prefill + answer_generation

Report cold ingestion separately from warm querying. Include CPU retrieval and transfers in end-to-end latency. Use the same output-length and decoding rules, and report latency at matched accuracy or an accuracy–latency curve.

Test short atomic facts first, then longer source passages. Respect the 64-token encoder limit: split long passages explicitly and count every encoded chunk. Do not obtain an apparent compression gain by truncating away most of the evidence.

Use encoder/reader weights, persistent per-fact storage and query-time KV cache as separate resource categories.

## 16. Efficient run order

| Stage | Runs to start | Decision enabled |
| --- | --- | --- |
| P0 | Tiny diagnostic and hardware profiling | Is the implementation trustworthy and feasible? |
| E1 screen | Released JEPA, ordinary embedder, frozen BERT | Is exact-fact information accessible? |
| E1 causal | C1 versus J1, one seed, matched views | Is the objective worth pursuing? |
| E2 pilot | Gold-text and two strongest latent candidates | Can the reader use future facts? |
| E3 pilot | One fixed stream, text RAG and finalists | Where does temporal failure occur? |
| E4 pilot | One drift sequence, map and no-map | Is stable alignment a distinct benefit? |
| Confirmation | Five seeds for selected contrasts | Are the effects robust? |
| E5 | Declared OAKS/MemoryAgentBench subset | Does the result extend beyond the generator? |

Do not run the full product of every model, objective, token budget, anchor count and stream. Diagnose first, then expand only the factor implicated by a concrete uncertainty.

A first useful checkpoint is the E1/E2 result: exact latent transmission versus oracle text. If that fails convincingly, the failure is already an informative conclusion and should change the design before a long continual-learning campaign.

## 17. Expected conclusions and how to interpret them

| Observation | Supported interpretation |
| --- | --- |
| JEPA improves calibrated geometry but not factual readout | Alignment did not translate into useful factual fidelity. |
| Text works; all latent readers fail with gold evidence | The latent bottleneck or reader is inadequate under this budget. |
| Ordinary and JEPA latents work equally | A learned latent interface works, with no established JEPA advantage. |
| Hybrid works; removing its latent component changes nothing | Exact payloads explain the gain. |
| Performance fails only as distractors accumulate | Retrieval/index interference is the main bottleneck. |
| Correct latest evidence is found but stale answers persist | Temporal evidence use, rather than retrieval recall, is failing. |
| Linear mapping restores held-out QA after encoder changes | Evidence for inexpensive interface stabilization. |
| Restored similarity does not restore QA | Geometry is an inadequate proxy for this functional goal. |
| New weights answer without memory but old facts decay | Parametric acquisition occurred alongside interference. |
| Small aligned reader matches text accuracy with lower full cost | Evidence for a practical resource advantage in the tested regime. |

These are interpretation rules, not predicted experimental outcomes.

A result on one small decoder, synthetic relations and short facts cannot establish general intelligence improvements or universal transfer across modalities. A carefully controlled negative result can still identify a real limit of semantic invariance for exact continual knowledge.

## 18. Reproducibility deliverables

For every run retain:

- Repository commit and file hashes; model/tokenizer revisions; dependency lockfile.
- Generator version, world seeds, split manifests and all rejection statistics.
- Prompt templates, normalization policy and output parser.
- Encoder training views, true microbatch sizes, optimizer settings and complete tuning ledger.
- Reader checkpoint, map, normalization statistics, memory event log and encoder-version policy.
- Per-question predictions, retrieved record IDs, evidence timestamps and ground truth.
- Per-episode metrics, performance by fact type and paired confidence intervals.
- Memory, timing and power/thermal measurements.
- A claim-to-experiment table explaining exactly which result supports each conclusion.

The accompanying YAML is a design specification, not a runnable training program. Its parameters should be implemented and frozen before final evaluation.

## Appendix A. Selective encoder loading

The following sketch follows the inspected loader. It has not been executed against the released checkpoint in this review.

    from pathlib import Path
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModel, AutoTokenizer

    repo = "galilai-group/platonic-captioner-photo"
    revision = HfApi().model_info(repo).sha
    root = Path(snapshot_download(
        repo_id=repo, revision=revision,
        allow_patterns=["text_jepa/*"],
    ))
    path = root / "text_jepa"
    tokenizer = AutoTokenizer.from_pretrained(path)
    encoder = AutoModel.from_pretrained(
        path, add_pooling_layer=False
    ).eval().to("cuda")

    texts = ["device norel_17 has rated voltage 23 volts."]
    lengths = tokenizer(texts, truncation=False)["input_ids"]
    assert all(len(ids) <= 64 for ids in lengths)

    inputs = tokenizer(
        texts, max_length=64, truncation=True,
        padding="max_length", return_tensors="pt"
    ).to("cuda")
    with torch.inference_mode():
        vectors = encoder(**inputs).last_hidden_state[:, 0].float().cpu()

Use the shipped tokenizer and last-layer CLS representation. The official wrapper does not automatically centre or normalize raw outputs. If using its optional stored mean, reproduce that choice exactly; for fresh-domain centring, fit on bootstrap data only.

The reviewed captioner.py file had Git blob SHA 097e84d2bee4d31524c6052e5f32eead2566ddf5. The reviewed Memorilla memory.py file had Git blob SHA 2815cc70168b4ccf2b94c4af0f2d718f256d15bc. These identify inspected file contents, not repository commits. Resolve and record full repository commits before execution.

## References and code

1. Huh et al., The Platonic Representation Hypothesis. [Project](https://phillipi.github.io/prh/), [paper](https://proceedings.mlr.press/v235/huh24a.html), [code](https://github.com/minyoungg/platonic-rep).
2. Balestriero and LeCun, Proving and Improving the Platonic Representation Hypothesis with JEPAs. [Paper](https://arxiv.org/html/2610.39302v1), [code](https://github.com/galilai-group/prh-proof).
3. Balestriero and LeCun, Platonic Reasoning. [Paper](https://arxiv.org/html/2611.41696v1).
4. Platonic Reasoning release. [Repository](https://github.com/galilai-group/platonic-reasoning), [usage](https://github.com/galilai-group/platonic-reasoning/blob/main/docs/USAGE.md), [loader](https://github.com/galilai-group/platonic-reasoning/blob/main/platonic_reasoning/captioner.py), [base encoder bundle](https://huggingface.co/galilai-group/platonic-captioner-photo/tree/main/text_jepa).
5. Gröger et al., Revisiting the Platonic Representation Hypothesis: An Aristotelian View. [Proceedings](https://proceedings.mlr.press/v306/groger26a.html), [code](https://github.com/mlbio-epfl/Aristotelian).
6. Fallahpour et al., Memorilla: Latent Semantic Memory for LLMs. [Paper](https://arxiv.org/html/2610.21375v3).
7. Memorilla implementation. [Repository](https://github.com/snap-stanford/memorilla), [memory module](https://github.com/snap-stanford/memorilla/blob/main/memorilla/memory.py), [LLM interface](https://github.com/snap-stanford/memorilla/blob/main/memorilla/llm.py).
8. Lu et al., Mixture-of-Memories. [Paper](https://arxiv.org/html/2610.25425v1).
9. Sui et al., TIMA. [Paper](https://arxiv.org/html/2611.35707v1).
10. Lei et al., δ-mem. [Paper](https://arxiv.org/abs/2605.12357).
11. δ-mem implementation. [Repository](https://github.com/declare-lab/delta-Mem).
12. Huang et al., LLM-JEPA. [Paper](https://arxiv.org/abs/2509.14252), [code](https://github.com/galilai-group/llm-jepa).
13. O'Neill et al., Can a Language Model Learn Facts Continually in Its Weights? [Paper](https://arxiv.org/abs/2607.11020).
14. Kim et al., OAKS. [ACL paper](https://aclanthology.org/2026.acl-long.1956/), [code](https://github.com/kaistAI/OAKS), [data](https://github.com/adobe-research/OAKS).
15. Poikarayil et al., When Retrieval Is Not Enough: Obsolete Facts in Agent Memory. [Paper](https://arxiv.org/abs/2610.36308).
16. Hu et al., MemoryAgentBench. [Repository](https://github.com/HUST-AI-HYZ/MemoryAgentBench).
17. Cartridges. [Paper](https://arxiv.org/abs/2506.06266), [code](https://github.com/HazyResearch/cartridges).
18. Behrouz et al., Language Models Need Sleep. [Paper](https://arxiv.org/abs/2606.03979), [October announcement](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/).
19. Yu et al., TokenMem. [Paper](https://arxiv.org/html/2607.22625v1). Anonymous implementation link was not verified as readable.
20. Park and Cho, Platonic Task Arithmetic. [Code and paper links](https://github.com/jhpark-ai/Platonic-Task-Arithmetic).
21. Qwen3-1.7B. [Model card](https://huggingface.co/Qwen/Qwen3-1.7B), [configuration](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json).
22. PyTorch. [CUDA/Blackwell guidance in 2.12 release notes](https://pytorch.org/blog/pytorch-2-12-release-blog/), [installation selector](https://docs.pytorch.org/get-started/).
23. LeJEPA implementation. [Wrapper](https://github.com/galilai-group/platonic-reasoning/blob/main/platonic/lejepa.py), [loss implementation](https://github.com/galilai-group/stable-pretraining/blob/main/stable_pretraining/methods/lejepa.py).

