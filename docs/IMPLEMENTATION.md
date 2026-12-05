# Implementation decisions

The first empirical decision concerns exact factual distinctions in the released representations. Both practical checkpoints have 768 outputs. A paired benchmark can reach a decision about those checkpoints before a decoder has learned to use either. The second decision concerns the ability of a frozen Qwen reader to follow a replacement value on an unchanged question. A large continual stream depends on success at this second gate.

## Work packages and interfaces

| Owner | Entrypoint | Inputs | Outputs and checks |
| --- | --- | --- | --- |
| Encoder adapter | `pcl.models.Encoder` | list of complete record texts, checkpoint alias | CPU float vectors, review tokenizer length before each forward, CLS for JEPA and normalized masked mean for MPNet |
| Fidelity study | `python -m pcl.e1` | seeded paired facts, fixed templates, both checkpoint adapters | paired raw scores, per-world and per-kind margins, uncertainty on matching examples |
| Reader study | `python -m pcl.reader` | question and selected vector for latent arms, question and evidence sentence for text | decoded prediction, exact score, counterfactual, gradient/weight diagnostics and elapsed time |
| Chronological memory | `python -m pcl.stream` | seeded mutations with event times | replayable records, current/historical lookup and protected-cohort checks |
| Alignment | `pcl.alignment.fit` | two matrices of corresponding bootstrap anchors | affine map, observed rank, held-out mapping errors and downstream QA when the reader gate permits |
| Review | independent Astra review | source, frozen decisions, raw outputs | check for split overlap, answer leakage, paired evidence, evaluation denominator, reproduced summaries and unsupported claims |

## Run order

1. Confirm the frozen local snapshots, including the tokenizer, and fail closed on missing assets. Cache downloads and package installs are outside the experiment commands.
2. Commit the experiment specification and record any departures before looking at held-out results. Preserve every diagnostic attempt. Only the diagnostic training set may guide fixes to the overfit instrument.
3. Run E1 and P0 one GPU process at a time. Use CPU time for replay and report validation.
4. Run E2 after the diagnostic gate. Evaluate each frozen reader on identical held-out bindings, new strings and evidence swaps. Document any arm that failed its diagnostic, even if another arm passes.
5. Apply the predefined decision rule. If short exact strings fail with oracle evidence, report this outcome and avoid attributing it to retrieval. Treat external stream QA, encoder migration and transfer to natural data as separate gated experiments.
6. Publish rerunnable code, environment and per-example results with the report. Keep large weights, optimizer state and private machine paths out of Git.

The original supplied proposal and SHA-256 manifest are under `proposal/`. The council's methods, memory and runtime documents describe the implementation and screening scope.

