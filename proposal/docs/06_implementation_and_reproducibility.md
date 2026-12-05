# Implementation blueprint and reproducibility

This chapter proposes the software boundaries needed to implement the research. The modules below are a design, not existing code in this archive. The goal is to preserve enough evidence that a result can be reproduced and its explanation challenged.

## 1. Keep the experiment's components independent

| Proposed module | Input and output contract | Reason for separation |
| --- | --- | --- |
| world_generator | Seed and schema → events, facts and QA | Truth must be executable and independent of model answers. |
| event_store | Events and query time → active or historical records | Temporal policy should not be hidden inside a retriever. |
| view_builder | Canonical fact → two validated text views | The meaning of positive pairs is an experimental variable. |
| encoder_runner | Text batch → vectors and provenance | Pooling, tokenizer and normalization must be explicit. |
| index | Query and eligible corpus → record IDs and scores | Retrieval can be exchanged without changing the reader. |
| reader | Selected vectors and question → decoder prefix | This isolates the latent interface. |
| decoder_runner | Prefix, prompt and policy → output text | Shared generation and parsing prevent accidental advantages. |
| scorer | Frozen prediction records and gold truth → metrics | Scoring must not change based on the preferred model. |
| profiler | Stage boundaries → timings and memory | Full cost cannot be inferred from token counts alone. |

Separate evaluation-only gold fields from model-visible fields in the API. A dictionary containing both a question and its answer should never be passed wholesale to a prompt formatter.

## 2. Explicit trainable state

Record a table for every run listing which components can update. In the initial reader experiment, encoder outputs are cached, decoder weights are frozen and only the projector learns. In the primary stream, all neural weights are frozen and only the store/index changes.

A later encoder-adaptation run has a different state policy. A parametric LoRA run has another. Do not infer the policy from filenames; record it in the manifest and verify the actual parameter flags.

Compute hashes or appropriate deterministic identity checks for frozen checkpoints before and after the relevant run. Do not hash the entire decoder after every minibatch; the purpose is to verify the declared condition without adding unnecessary work.

For a frozen decoder, input gradients remain necessary during projector training. A successful check must establish both nonzero projector gradients and unchanged decoder parameters.

## 3. Normalization belongs to the checkpoint

An encoder checkpoint alone does not determine the representation used by the experiment. Also save:

- Tokenizer revision.
- Input-length policy.
- Special-token handling.
- Pooling rule.
- Centering mean.
- L2-normalization choice.
- PCA/whitening matrix if used.
- Floating-point precision.
- The data split used to fit every statistic.

Recomputing a mean using the entire final memory gives access to future data and changes the interface. In the primary fixed-interface experiment, statistics are fitted on bootstrap data and retained.

For the released JEPA, follow its intended CLS preprocessing. For an ordinary sentence embedder, follow its own intended pooling. The practical checkpoint screen compares correctly used models. The same-initialization objective experiment then holds those decisions constant.

## 4. Memory and checkpoint formats

Use an event log as the auditable source of truth. Store active-state indexes as derived artifacts that can be rebuilt. A practical representation consists of a typed metadata table and memory-mapped numerical arrays rather than a large graph of duplicated Python objects.

Each vector should be traceable to a record, text hash, encoder revision and preprocessing configuration. If ingestion maps the vector into reference coordinates, also record the map version.

A training checkpoint should include the trainable state, optimizer, scheduler, random-number states and current data position. For JEPA regularization, preserve any internal counter or randomness needed by the actual implementation.

A resumed run should continue the same sample schedule. If it cannot, label the continuation and its changed exposures rather than claiming exact continuation.

## 5. Prediction records are the evidence

The included [prediction template](../templates/prediction_record.json) is an evaluation-output contract. It deliberately contains gold truth and is not suitable for model inputs.

For each query retain its identity, world and episode, subject cluster, question text, evidence IDs, selected evidence versions, output text, parsed answer and scoring decision. Store timing stages and token counts on the same query or in a joinable profiling table.

When an answer is wrong, these records should let a reviewer determine whether:

1. The required fact existed at that point.
2. The store represented the correct current state.
3. Retrieval selected all required records.
4. The reader received those records.
5. The generated answer followed a stale value.
6. Parsing or output truncation changed the score.

Saving only aggregate accuracy makes those explanations impossible to separate later.

## 6. Required correctness checks

The necessary checks validate experimental assumptions:

- Event replay produces the declared current and historical states.
- The protected cohort is never intentionally mutated.
- Training and final entities/worlds do not overlap.
- All rendered positive views retain their required fields.
- Input truncation cannot silently remove a decisive field.
- Pure-latent inputs cannot read original text or exact values.
- The same question receives the same evidence IDs in shared-retrieval comparisons.
- Both records are required for a two-hop gold-evidence case.
- A 32-fact overfit can succeed before scientific testing.
- Restarting the process does not remove persistent-memory behaviour.
- Frozen components remain frozen.

These checks are more valuable than a large number of tests that only mirror implementation details.

## 7. Prevent hidden selection

Maintain a run ledger with every attempted configuration, including OOMs and failed objectives. Record why a follow-up was chosen. A pilot may guide a design amendment, but final-test outcomes must not select the reported checkpoint.

Before final evaluation, lock the generator, seeds, primary contrast, endpoint, stopping rule, normalization, prompt, parser, abstention rule and statistical procedure.

Use the same validation-trial budget for comparable methods. If one method receives additional engineering, disclose it and separate practical best-effort performance from a tightly controlled objective comparison.

A negative result after a small budget means the tested setting failed under that budget. It is not a proof that no larger model or longer training could work. A positive result after extensive tuning must account for that effort.

## 8. Practical run ledger

The included [manifest template](../templates/run_manifest.yaml) should become one completed file per run. Resolve null revision fields when downloading the actual models. Record repository commits rather than assuming a moving main branch can be reproduced later.

Save a human-readable note alongside the machine-readable configuration:

- What question this run answers.
- Which component changes.
- Which comparison makes that change interpretable.
- What would count as a useful or negative result.
- What was actually observed.
- Which follow-up, if any, the observation justifies.

The “actually observed” section stays empty until execution.

## 9. Sources and implementation reuse

The [source index](../references/sources.csv) provides original URLs. Reuse an implementation at a recorded commit and retain its license and attribution when incorporating source code.

The prototype should borrow only components needed for the planned comparison. Importing an entire large-model application may silently add large checkpoints, custom kernels or distributed assumptions that the local study does not require.

For the first run, avoid promising an exact dependency lockfile before a supported environment has been tested. Produce that lockfile as a smoke-test artifact. This archive provides design choices, not a falsely verified installation.

## 10. What makes a conclusion reviewable?

A defensible conclusion links a claim to a specific contrast and its evidence. For example:

> With the same decoder, bootstrap QA, evidence records and reader budget, the selected JEPA arm changed exact new-string accuracy by X points across the five declared worlds.

That statement can be assessed if the per-world scores, raw predictions, intervals and provenance are available.

By contrast, “the latent spaces look aligned, therefore the model learned the new facts” skips the necessary functional evidence. The proposed project is designed to avoid that leap.

