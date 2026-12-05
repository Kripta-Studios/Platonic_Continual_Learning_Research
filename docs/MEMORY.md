# Temporal memory and evaluation

The primary experiment measures acquisition through writes to external memory with fixed encoder, reader and decoder weights. The generator provides structured mutation and time metadata. This chapter specifies proposed experiments. A successful replay check establishes store correctness. A claim about neural performance additionally requires predictions from the declared model arms.

## Generator and store contract

Generate disconnected worlds from independently derived bootstrap, validation, pilot and final seeds. Split entities, graph components and rendering templates before generating examples. Draw values independently of names and record order. Reserve complete strings for the novel-string stratum and allow familiar characters and subtokens. The novel-binding stratum can reuse values. Save the generator revision, seed namespaces, partition digests, event order and query-panel digests.

An event carries a world ID, opaque event and source IDs, subject, relation, operation, valid-from time and observed-at time. Inserts and replacements carry a typed value, unit and polarity. A retraction identifies the active binding to close. In the initial study one event occupies each logical tick and both timestamps coincide. Functional attributes have one active value per subject and relation. Directed multi-valued relations require an edge identity so deleting one edge preserves the others. Store negation explicitly and distinguish an asserted negative from missing evidence.

Append an immutable event, then materialize version intervals and searchable records. A replacement closes its predecessor at tick t and opens its successor at t. A retraction closes the predecessor and preserves historical access. Use half-open intervals. At evaluation cutoff c and queried time s ≤ c, score against replay of events observed through c whose effects apply at s. Restrict store visibility to that same cutoff. Under delayed observations a later-known interval endpoint would leak future knowledge, so introduce that condition only with explicit as-of-observation reconstruction.

Reject illegal transitions before publication. Replaying a duplicate event ID with identical content has one effect. Conflicting reuse is an error. Persist a committed event offset and deterministic index revision so restart can reconstruct the index from the log. Make new records queryable only after publishing their latents, keys and intervals together. Record version ID, source pointer, encoder and map revision, dtype and vector shape. The scoring process owns canonical values and gold support sets. The pure latent decoder receives only the question, common prompt and projected retrieved vectors. Audit that route separately from the text baseline.

An acceptance fixture inserts voltage 23 at tick 1, replaces it with 32 at tick 3 and retracts it at tick 5. At cutoff 5, queries for ticks 0, 1, 2, 3, 4 and 5 must yield unknown, 23, 23, 32, 32 and unknown. Repeat after replay and process restart. Cover duplicate application, direction swaps, two simultaneous active edges on a multi-valued relation, protected subjects, a query before insertion and a mixed-version two-hop path. Compare materialized answers with an independent simple chronological replay across sampled worlds.

## E3 · Frozen stream

Start with 1,000 initial facts including 200 protected from replacement and retraction. In each of ten episodes schedule 750 inserts, 200 replacements and 50 retractions. Sample eligible active bindings and verify counts plus the final supply of at least 2,000 distinct queryable new subject clusters before locking the schedule. For a functional-only schedule this gives 8,000 active bindings after the last episode. The log retains closed versions. Hash all frozen neural parameters before and after the stream.

Generate 256 queries per episode and 3,000 at the final checkpoint. Reserve 2,000 final direct queries for distinct new subjects and 1,000 for diagnostics. Freeze family weights and panel quotas on validation, retaining a linked protected cohort for paired change estimates. Include current, historical, retracted, never-observed, future-before-insert and two-hop cases. Use a canonical unknown output. Give each two-hop question an explicit support set valid at one common time. When alternative paths suffice, store all admissible minimal support sets.

1. Evaluate oracle evidence on exactly the same questions in all arms. Include no memory, raw text, bootstrap-adapted text and matched latent-reader arms. For counterfactual pairs change only the supplied value and check both exact outputs. In a separate pair keep the current record in place and replace an unrelated distractor with its superseded competitor, matching ordering and evidence budget.
2. Freeze retrieval keys, return the same ranked IDs to each reader, and apply the same temporal eligibility filter. Run k = 1, 4 and 8 as budget permits. Subsequently compare lexical, ordinary dense and JEPA retrieval with a fixed reader. Restrict direct subject lookup to its labeled oracle diagnostic. Persist the actual ranked IDs so evidence handling can be reproduced.
3. Report new-fact macro exact accuracy, protected-cohort change, obsolete answers on replaced facts, historical exact accuracy and false answers on unknowns. Report all-support retrieval recall and conditional QA with its denominator. Mark multi-hop recall structurally impossible when k is below the minimum support size. Treat intentionally changed truth separately from forgetting. Reopen persisted memory in a fresh process and repeat a deterministic panel.

Predeclare one confirmatory contrast, family weights and parsing rules before final access. Pair model arms on every question. Report world-level results and paired 95% intervals by resampling worlds and then subject clusters within worlds, keeping repeated queries together. For five finalist worlds use 10,000 resamples and acknowledge the limited independent-world count. For protected loss defined as baseline accuracy minus later accuracy, an upper interval bound at most 2 percentage points supports the proposed retention margin. A point loss inside the margin with a wider interval leaves retention inconclusive.

## E4 · Encoder drift with a fixed reader

After reproducible E2 oracle fidelity and an interpretable E3 result, adapt a copy of the encoder on a declared distribution shift using permitted training data. Preserve frozen retrieval keys and the E0 reader. Under paired oracle evidence compare these conditions on pre-update and post-update records separately.

| Condition | Historical values | Newly ingested values |
| --- | --- | --- |
| Frozen reference | E0 | E0 |
| Uncorrected mixed coordinates | E0 | Et |
| Calibration at write | E0 | Et mapped into E0 coordinates |
| Full historical re-encoding | Recompute with Et and the same map | Et and that map |

Fit centered row-vector ridge or orthogonal Procrustes maps from Et to E0 on 300 bootstrap anchor pairs. Use separate validation data for map selection and disjoint held-out anchors for reporting. Store calibration means, normalization, regularization, fit rank, map revision and input revision. Ten centered pairs span at most nine directions. Expand to 10, 30, 100 and 1,000 only after the 300-anchor result addresses the functional question. A refit that remaps historical records requires retained source or native latents. Record the input material used and bytes read and rewritten.

Quantify actual degradation from the frozen reference and recovery over uncorrected Et in paired exact QA, including opaque strings. Report held-out map error and spectrum alongside QA. If drift causes negligible functional loss, recovery is uninformative. If the required shift breaks factual readout even after reader recalibration in a labeled diagnostic, map failure alone cannot identify a coordinate problem. Time calibration, ingest and full re-encoding separately. With fixed keys, index rebuild cost arises only if implementation actually rebuilds the index.

## E5 · External validation

Advance after a reproducible synthetic result with a documented mechanism or failure. Audit the proposed OAKS and MemoryAgentBench tasks for released revision, license, split, chronology, provenance, contamination and scorer availability before acquiring data. Choose a subset with explicit temporal answers and enough metadata to score current and superseded claims. Freeze subset IDs, event mapping and exclusions before viewing test predictions. Missing historical or retraction labels limit the metrics that can be transferred.

Preserve official chronology and scorer, plus the paired comparison of raw text and latent evidence wherever evidence can be matched. Report the task's official metric separately from any supported synthetic-style exact metric. Distinguish oracle structured ingestion from extracting times or facts from documents, reporting parser failures if extraction is required. Publish subset counts, query coverage and exclusions. Optional LoRA acquisition needs its own compute and rehearsal budget and evaluation with external memory disabled.

## Resource order and stopping decisions

Run replay, split and persistence checks on CPU first. On the 12 GB laptop GPU, prioritize the tiny overfit, matched E1 arms and E2 oracle readout before encoding the long stream. Gate E3 on prespecified validation fidelity and evidence-switch behavior. Failed gates lead to a documented diagnosis. Cache one retrieval key and one latent per record, project only selected records and run arms sequentially. Start with one pilot world and expand only locked finalists to five worlds.

Measure ingest, retrieval, prefill and generation separately, plus cold and warm end-to-end latency at the same batch size, output limits and hardware state. Synchronize GPU timing. Report allocated and reserved VRAM, host RAM, source retention, keys, values, index, versions and calibration bytes. Amortized seconds per query equal total update seconds divided by the query count plus mean query seconds at the stated workload. The proposed efficiency gate requires an accuracy-difference lower 95% bound above −2 percentage points and a latency ratio at most 0.75 against matched text. Spend remaining compute on E4 only if there is measurable drift, and on E5 only if the task audit permits an interpretable comparison.

The numerical budgets and thresholds originate in the [archived experiment specification](../proposal/config/experiment_spec.yaml). The [archived data chapter](../proposal/docs/03_data_and_experiments.md) describes the stream design and benchmark candidates.
