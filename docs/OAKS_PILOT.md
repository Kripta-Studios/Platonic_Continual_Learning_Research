# OAKS-B temporal reader pilot

The [frozen protocol](OAKS_PILOT_PROTOCOL.md) and [128-query test panel plus 15 development queries](../results/oaks_pilot/manifest.json) define the pilot. The dataset supplies a chronological list of curated factual sentences alongside each original chunk. This evaluation uses those sentences and grants extraction from raw narrative. A lexical retriever ranks all visible sentences at each cutoff. The evaluation therefore tests evidence selection among curated facts and interpretation of those facts by a frozen Qwen3-0.6B on eight held-out histories.

Each held-out history contributes one question per type. Rows cover the first annotated observation and three consecutive observations surrounding one change. The stable row is the first chunk after the change. The source evidence available to the decoder ranges from zero to three sentences. There are 88 test questions with three sentences, seven with two, eleven with one and 22 with none. Hybrid presents the highest-ranked fact in text and the others as MPNet prefixes. For a single retrieved fact its prompt matches text. With empty retrieval all four model prompts coincide. The frozen prefix projector was trained on synthetic unit colors and numeric codes. Its transfer to these names and question types is under evaluation.

The one-step carry baseline uses Qwen's textual prediction at the immediately preceding chunk, including when that prediction was wrong. A supplementary recursive carry baseline makes one text prediction per question and persists it across all later observations. The previous-gold diagnostic receives a known previous answer. The source's lists contain acceptable verbalizations, including numbers and their spelled-out forms. Exact-match scoring accepts any one alias after applying the authors' normalization. Question-macro accuracy uses the four sampled cutoffs per question, so it equals row accuracy on this balanced panel. The upstream full-stream accuracy also averages over all annotated cutoffs, including long unchanged runs. The panel's percentages describe this sampled distribution.

## Development readability

The original instruction yielded 2/15 normalized exact answers on single-sentence development queries and stopped at its gate. Eight completions returned “Unknown.” Five other completions mentioned the correct place in a sentence. Two gave the place followed by a period, which the official normalization accepts. The [development-only amendment](OAKS_PROMPT_AMENDMENT.md) compared the published E2 instruction with its two-demonstration variant and reserved additional development events for confirmation. The E2 instruction alone recovered 15/15 on the original fixture. [Original raw predictions](../results/oaks_pilot/dev-raw.jsonl) · [Frozen confirmation fixture](../results/oaks_pilot/amendment-fixture.json)

The two-example variant also scored 15/15. The preset tie-break selected E2 without examples, which then recovered 14/14 places from separate development events. Development inference across both candidates and the fresh-event confirmation consumed 88.23 timed seconds, excluding loading and hashing. Calibration tested direct person-to-place questions. [Selection record](../results/oaks_pilot/amendment-selection.json) · [All amendment outputs](../results/oaks_pilot/amendment-raw.jsonl)

The original run recorded the code and raw-output hashes at execution time. Its traces and frozen protocol remain verifiable. The two Python source files were subsequently extended for the amendment, and the repository has no separate byte-for-byte snapshots of those original files. The development command still supports the original instruction, decoder and evidence fixtures. [Original run hashes and timings](../results/oaks_pilot/dev-costs.json)

## Held-out results

Each scored observation has 32 questions. “Obsolete” counts predictions on the changed observation matching the superseded answer. A model can miss the current answer without returning its predecessor.

| Reader or control | First | Prior | Changed | Stable | Obsolete | Total |
|---|---:|---:|---:|---:|---:|---:|
| Retrieved sentences | 2 | 7 | 8 | 9 | 5 | 26/128 |
| MPNet prefixes | 3 | 6 | 3 | 4 | 9 | 16/128 |
| Top sentence plus remaining prefixes | 2 | 6 | 4 | 4 | 5 | 16/128 |
| Empty evidence | 1 | 7 | 4 | 4 | 7 | 16/128 |
| Persist the first text prediction | 2 | 7 | 4 | 4 | 7 | 17/128 |
| Copy the preceding text prediction | — | — | 8 | 8 | 7 | 16/64 |
| Copy the preceding gold answer | — | — | 0 | 32 | 32 | 32/64 |

On the predeclared changed cohort, hybrid minus text was −12.50 percentage points (paired stream bootstrap 95% interval −21.88 to −3.12). Four streams contributed one fewer correct hybrid answer each; four tied. Text got both sides of one transition correct out of 32. The latent, hybrid and empty readers got both sides of zero transitions correct. In 18 transitions the textual input remained identical across the change, bounding simultaneous accuracy even for a perfect reader of those inputs. Among the seven simple changes whose audited witness agreed with the released label, text recovered four, hybrid two, latent zero and empty zero. The eighth case had a disagreement between the final movement in its chunk and the released annotation. All primary results use the released labels. [Raw test generations](../results/oaks_pilot/test-raw.jsonl) · [Scored rows and labels](../results/oaks_pilot/test-scored.jsonl) · [Results by stream and family](../results/oaks_pilot/test-scores.json) · [Evidence audit](OAKS_SUPPORT_AUDIT.md)

| Resource on the 128-query workload | Retrieved text | MPNet prefixes | Hybrid |
|---|---:|---:|---:|
| Input tokens overall | 10,788 | 10,574 | 10,655 |
| Generated tokens overall | 588 | 593 | 645 |
| Mean retrieval plus read (s) | 1.544 | 1.526 | 1.642 |
| p95 retrieval plus read (s) | 2.728 | 3.582 | 3.068 |
| Mean including amortized ingestion (s) | 1.549 | 1.554 | 1.670 |

The eight test histories comprise 688 curated statements. Their UTF-8 sentence payload totals 28,229 bytes. Their bfloat16 vector payload totals 1,056,768 bytes and the persisted vector archive occupies 1,072,702 bytes. Lexical retrieval reads the shared curated text in every evidence arm. Hybrid additionally renders one selected sentence verbatim. CPU source verification and materialization took 0.656 s; encoding and persistence added 2.952 s, with 0.092 s to reopen the archive. One warmed batch-one measurement per question included prompt/tokenizer construction, projection if used and generation. CPU lookup was timed separately and added to the read measurement. A full-stream ingest was amortized over 128 distinct queries per condition. In this workload hybrid's amortized latency ratio against text was 1.078, exceeding the preset 0.75 ceiling. Its accuracy interval also crossed below the −2-point minimum. Serving measurements on this laptop apply to these short facts, decoder and outputs. [Timings and sizes](../results/oaks_pilot/test-costs.json)

An independent pass applied the three extraction, normalization and exact-match functions from the pinned upstream scorer to all 768 scored test responses, including derived controls, and all 59 development responses. Every correctness flag matched. Of 197 distinct reconstructed inputs in the 512 held-out generations, 125 occurred more than once. All 440 outputs for these repeated inputs had identical token sequences within their group. [Trace audit](../results/oaks_pilot/trace-audit.json)

## Reproduction

Place the unmodified JSON from the [pinned Adobe dataset](https://github.com/adobe-research/OAKS/blob/0bbc4b3877eae5f9335f07c5e485aabf1d9136e9/data/oaks-babi/oaks-b.128k_split_2k.json) at `runs/external/oaks-b.json`. Its source terms also apply to the annotations and questions in the [pilot artifacts](../results/oaks_pilot/OAKS-LICENSE). Model releases and interpreter setup are in the [local runtime instructions](RUNTIME.md).

~~~powershell
$py = (Resolve-Path '..\marine-echo-jepa\.venv\Scripts\python.exe').Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
& $py -m pcl.oaks_pilot prepare --out runs/reproduced-oaks
& $py -m pcl.oaks_reader dev --out runs/reproduced-oaks
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
& $py -m pcl.oaks_amendment prepare --out runs/reproduced-oaks
& $py -m pcl.oaks_amendment evaluate --out runs/reproduced-oaks
& $py -m pcl.oaks_reader test --amended --out runs/reproduced-oaks --work runs/reproduced-oaks/store
~~~

Preparation verifies the source digest. Inference verifies the original manifest and protocol hashes, checks each fact's stream and cutoff, and passes the question, selected evidence and common instructions to the decoder. Test inference requires a passing development score. The MPNet store encodes each sentence individually, closes and reopens its bfloat16 tensor archive, and projects the retrieved vectors on demand. All test statements can be encoded in one offline pass because they are encoded independently and no later records enter an earlier retrieval. The timing report includes full-stream encoding and persistence.

The sampler consults gold aliases to identify genuine changes and stable successors. Record selection for the held-out readers consults only the released question and visible facts. The decoder sees the chronology tags of retrieved records and the question. It receives no cohort name, previous prediction or alias list. The curated facts give upstream supervision for extracting statements. The [pre-score witness audit](OAKS_SUPPORT_AUDIT.md) checked simple-change supporting evidence against its raw chunk and the released labels.

The raw files store completion text, generated token IDs, source IDs, IDs supplied as continuous prefixes, input lengths, truncations and measured read latency. Each source ID is stream/chunk/zero-based sentence ordinal, pointing to `world.data.facts[str(chunk)][ordinal]` in the pinned source. Scored rows retain released aliases, cohort, normalized accuracy and superseded-answer checks. The score routine can be rerun independently with `python -m pcl.oaks_pilot test --out runs/reproduced-oaks`.
