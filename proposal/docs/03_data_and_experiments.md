# Data design and first experiments

This chapter explains how to turn the proposal into a test with unambiguous factual truth. The settings are proposed design choices. They are not measured results. Read the [complete protocol](00_research_protocol.md) for the corresponding literature and the [evaluation chapter](04_evaluation_and_interpretation.md) for formal scoring.

## 1. Why start with invented worlds?

An ordinary question about a well-known place or person is a weak test of new knowledge. A pretrained language model may already know the answer, infer it from linguistic regularities or select a plausible value from its prior. A successful answer would then tell us little about the memory.

Invented worlds let us assign values independently of names. A device's serial code is generated randomly; its spelling, ordinal position and other attributes provide no clue. The only route to a correct fresh answer is the designated evidence.

This does not make synthetic tasks sufficient for a final research claim. It makes them useful instruments for separating mechanisms. External benchmarks follow after the instrument works.

## 2. Ground truth should be a state machine

Store every change as an event. At logical time t, the current world is obtained by replaying the events observed up to t. The answer generator queries that world, rather than asking a language model to invent gold answers.

A minimal event has:

| Field | Role |
| --- | --- |
| event_id | Unique identifier with no encoded answer. |
| entity_id | Subject of the factual statement. |
| relation | Attribute or directed relation. |
| value | Canonical value, including exact spelling where relevant. |
| unit and polarity | Explicit quantity and negation information. |
| valid_from | When the statement becomes true in the world. |
| observed_at | When the system receives it. |
| operation | Insert, replace or retract. |
| source_id | Traceability, with no hidden answer shortcut. |

Initially set valid_from equal to observed_at. This removes delayed observation as an extra variable. A later extension can introduce it explicitly.

Use half-open validity intervals: a record valid on [3,5) applies at times 3 and 4, and its successor applies at time 5. This convention eliminates ambiguity at replacement boundaries.

For a functional attribute, replacing a value closes the old interval and creates a successor. Retraction closes the active interval and leaves the current value unknown. Historical queries can still refer to the earlier valid interval. Retraction is not a claim that the old information has been physically erased from every stored representation.

Directed, non-functional relations need separate semantics. A person can own several objects. Do not silently force that relation into the same unique-value policy as a device serial number. Declare each relation's cardinality in the generator.

## 3. Partition by entities and worlds

The initial allocation is 20,000 bootstrap facts, approximately 50,000 bootstrap QA examples, and 2,000 validation facts. These numbers define an initial budget rather than a guarantee that every reader will converge.

Split the entity universe before rendering statements or questions. Keep every version, paraphrase and relation involving a designated subject in its split. For graph tasks, split by disconnected generated world or graph component to prevent a path crossing the training/test boundary.

Use independent seed namespaces for:

- Bootstrap worlds.
- Validation worlds.
- Pilot worlds.
- Final worlds.
- Encoder initialization and optimizer randomness.
- Retrieval distractors.
- Statistical resampling.

An integer reused for two namespaces must not regenerate the same world. Save the namespace-to-seed mapping.

Hold out surface templates as well as facts. If training asks “What is X's code?”, evaluation can ask a structurally different question. The model should not receive the identical write-time question as its only evaluation query.

## 4. Distinguish two kinds of novelty

In the novel-binding condition, the answer vocabulary is familiar but the assignments are new. A model may have seen “amber”, “violet” and “green”; it has not seen which colour was assigned to a new device.

In the novel-string condition, the full answer string is new. For example, each six-character code is absent from bootstrap, though its characters and component subtokens are available.

These conditions must have separate denominators and results. A classifier over familiar categories can perform well on the first while being incapable of transmitting an arbitrary new code.

Use lower-case identifiers with the released uncased encoder. Include minimum-edit-distance controls, but verify that different identifiers remain distinguishable after tokenization. Never generate two labels that collapse into the same tokenizer representation while treating them as separate recoverable facts.

## 5. Views must preserve the information being tested

For a fact with subject norel_17, relation rated_voltage, value 23 and unit volts, acceptable views can change grammar:

- “Device norel_17 has a rated voltage of 23 volts.”
- “The rated voltage of norel_17 is 23 volts.”

A view that says only “norel_17 is an electrical device” removes the answer. It can be a deliberate lossy control, but it is not an equivalent factual view.

Validate equivalence against the generator's fields. Preserve subject and object identities, direction, numerical value, unit, polarity and time. Reject paraphrases that fail any required field.

Configure two complete global views, zero local views and no later span cropping or masking. Tokenize both views before training and reject or deliberately split examples that exceed the input limit. Log all rejected examples by fact family: an augmentation pipeline that disproportionately rejects numbers can bias the comparison.

Construct hard negatives within the declared exposure budget. Both trained objectives see the same underlying records and positive views; the contrastive objective uses other records as negatives. Extra mining or forward passes count toward compute.

## 6. Design the first comparison before training

The released JEPA and an ordinary sentence embedder are a practical checkpoint screen. Their pretraining histories differ, so a difference is not a causal estimate of the JEPA objective.

The causal experiment starts from the same pretrained BERT weights:

| Arm | Purpose |
| --- | --- |
| Unchanged encoder | Cheap reference for what initialization already provides. |
| Contrastive, preserved facts | Tests a conventional embedding objective under the same views. |
| LeJEPA, preserved facts | Tests the proposed noncontrastive objective. |
| LeJEPA, lossy views | Tests whether view design removes needed detail. |
| Both objectives with the same exact-field head | Separates extra factual supervision from the objective. |

Use the same trainable capacity, data order, view budget and selection budget where applicable. Equal optimizer steps do not necessarily imply equal compute; retain both exposures and measured time.

Before reader training, inspect exact-record ranks, hard-negative margins and readouts. Train a linear probe over seen categories and a modest nonlinear or character readout for novel combinations. Do not demand that a closed-label classifier output a category never included in its output vocabulary.

## 7. Oracle evidence makes the reader experiment interpretable

The first reader comparison should receive the correct records by construction. For one-hop questions, give the one required fact; for two-hop questions, give both required facts. A method does not receive additional uncounted supporting evidence because it uses a different representation.

Compare no evidence, raw text, unchanged-encoder latents, contrastive latents and JEPA latents. A matched-bootstrap-supervision text adapter is required for strong superiority claims against text. Every adapter is frozen before the final fact stream.

A pure-latent decoder receives the question and projected evidence vectors, not the original fact text, exact value metadata or answer-bearing file paths. The evaluator may keep that information to compute truth, but it must be inaccessible to model input construction.

Use deliberately wrong evidence to test reliance. Replace the correct code with another code while preserving the subject and sentence form. A system that ignores this intervention may be answering from a prior or an implementation shortcut.

If a latent reader fails, repeat with more prefix capacity as a diagnostic only after checking gradients and a tiny overfit. Record the original failed configuration. Capacity changes should answer a specific uncertainty, not become unlimited tuning.

## 8. The continual stream

Begin with 1,000 initial facts, then execute ten episodes of 1,000 events: 750 inserts, 200 replacements and 50 retractions. Protect 200 initial facts from intentional change.

Generate valid event schedules before evaluating models. Replacements must target an active eligible key. Retractions must have a defined effect. If a desired event cannot be sampled, the generator must handle it deterministically and record the reason, rather than quietly changing the event proportions.

Ensure the final active store still contains enough independently queryable new subjects for the planned 2,000 direct queries. This is a generator invariant to verify, not an assumption implied by the total number of inserted records.

After each episode, generate the predeclared 256-question panel without looking at model outputs. The panel covers new, old unchanged, replaced, historical, unknown and two-hop queries. The repeated retention subset should remain identifiable across episodes.

Ask some future-fact questions before insertion. Those controls should show that the random value is not available before its memory write. Do not use the outcomes of these queries to choose which facts to insert.

Restart the evaluation process at selected checkpoints, reload the memory and repeat a fixed deterministic panel. This verifies persistence independently of an in-session KV cache.

## 9. Separate retrieval from temporal filtering

In the first end-to-end comparison, use a shared frozen retriever so the latent readers see identical record IDs. Later hold the reader fixed and compare retrievers.

Version selection receives the same metadata in every arm. If a current query filters out historical versions, apply the rule to both text and latent methods. If the experiment intentionally includes obsolete evidence, include the same competing versions for both.

An exact entity-key lookup can diagnose an upper reference for structured input. It should not be confused with open retrieval and should not be given only to the proposed model.

For two-hop questions, score whether both required records occur in the selected set. Finding one of them is insufficient. Report distractor type as well as count: random unrelated facts, near-duplicate entities and stale versions can produce different failures.

## 10. Update the encoder only after the fixed system is understood

Once new facts can be used with a frozen encoder, introduce controlled shifts in wording and relation diversity. The decoder and its original reader remain fixed.

Use a bootstrap anchor set to compare updated encoder outputs with original reference outputs. Fit the alignment map on those anchors alone. Query performance on held-out facts then measures whether compatibility was restored.

Maintain a clear policy for old embeddings. They can remain in the original coordinates while new vectors are mapped into that reference space, or all memories can be recomputed. These are different policies with different costs. Store the encoder and map versions for every record.

A map that restores similarity but not factual QA has not met the functional objective. Conversely, a small map that restores exact answers without expensive re-encoding would be a meaningful positive result.

## 11. External validation and scope

The next benchmark should preserve chronological state changes and exact answers. The [OAKS dataset and code](https://github.com/kaistAI/OAKS) provide a natural next step. Use a declared subset and retain official time-indexed answers. Label the subset result accurately.

The stale-evidence diagnostic is motivated by [When Retrieval Is Not Enough](https://arxiv.org/abs/2610.36308). Keep the latest fact in both evidence conditions, changing only an unrelated distractor into an obsolete competitor. This tests evidence use after retrieval has succeeded.

A separate parameter-learning study may update LoRA adapters. Evaluate those models without the external memory when claiming that facts were acquired parametrically. The frozen-memory experiments cannot establish that claim.

## 12. What to produce at the first checkpoint

The first research checkpoint should contain:

- The generated-world and split manifests.
- The released-encoder screen.
- The controlled objective comparison.
- Oracle-text and oracle-latent results on new bindings and new strings.
- Counterfactual evidence interventions.
- Actual memory and time measurements.
- A decision on whether the long stream is justified.

These outputs are sufficient to make a useful decision even when the answer is negative. They tell us whether to improve the encoder, reader, retrieval or temporal policy before spending more compute.

