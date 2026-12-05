# Frozen-reader stream with an encoder switch

The diagnostic tests whether a frozen Qwen3-0.6B reader can return values from a persistent, versioned memory as new records arrive and the writer switches encoders. It uses the frozen E2 MPNet projector and the validation-selected JEPA rendering with a 10-anchor affine map into MPNet space. This is a separate diagnostic from the earlier storage gate.

## Workload

The deterministic seed is 88022. The log starts with 1,000 insertions, 200 of them protected, followed by 10 episodes of 1,000 committed mutations each. Every episode contributes 750 insertions, 200 replacements, and 50 retractions. Colors and access codes account for half of every operation. The 8,500 synthetic subjects have opaque identities in a separate namespace and the 5,250 distinct four-digit code values exclude values in E2 and the rendering study. Color replacements always differ from the predecessor. Incoming records switch from MPNet to JEPA after tick 6,000. New records also get a separate MPNet payload after the switch for the native counterfactual. Every operation, including retraction tombstones, gets an encoder payload. The tombstones affect visibility through their event metadata.

The event store commits and reopens its log from disk. SQLite stores bfloat16 vectors keyed by encoder version and event ID, with 11,000 MPNet rows and 5,000 JEPA rows. The diagnostic checks the SHA-256 of all 6,000 original MPNet payloads immediately before and after the switch and checks the full payload digests before and after evaluation. It also checks the frozen decoder parameter fingerprint. The alignment transform is applied on reads only.

## Scoring

Each checkpoint has 64 questions, with four questions per field in each of eight cohorts. The cohorts cover recent acquisitions, current replacements, historical predecessors of replacements, current retractions, historical predecessors of retractions, protected bindings, queries just before an insertion, and subjects that never occur. After the switch, the sampled replacement and retraction pairs have pre-switch predecessors. Current and historical questions about a replaced binding also test whether the completion matches the wrong version. For historical questions, the query timestamp travels as retrieval metadata, and the reader sees only the evidence eligible at that timestamp.

A replay builds each lexical index from the visible log prefix. The fixed weighted lexical ranker scores overlapping terms and weights opaque device identifier terms fourfold. The highest-ranked of three candidates with the identifier token found in the question is accepted. The task gives the identifier verbatim in every question, so the retrieval ceiling measures this specific setting. The expected evidence ID and answer come from an independent chronological replay. The storage truth arm checks exact lookup through event intervals, and the lexical lookup arm returns a retrieved field value directly. Both emit `unknown` when their lookup is empty.

All neural arms use the same question and accepted evidence ID. The text arm receives the original sentence. The native latent arm receives the cached MPNet vector. Both mixed latent arms keep the pre-switch MPNet payloads. For post-switch evidence they receive the cached JEPA vector, either directly or after applying the selected affine map. On empty retrieval all four share one Qwen generation with the frozen reader's empty prompt. This measures its spontaneous output under the original instruction, which has no explicit `unknown` fallback. Greedy generations are scored by exact string match after trimming whitespace.

## Observed results

The lexical ranker recovered **400/400** eligible evidence IDs and returned no accepted evidence on **240/240** unanswerable questions. Storage lookup and lexical lookup each returned **640/640** exact answers. The persisted event log matched the replay revision, and all payload and decoder fingerprints matched across the checks.

![Exact answers per checkpoint across the encoder switch](../results/frozen_stream/episodes.png)

| Committed tick | Retrieved text | Native MPNet | Mixed unaligned | Mixed aligned |
|---:|---:|---:|---:|---:|
| 2,000 | 40 | 19 | 19 | 19 |
| 3,000 | 40 | 20 | 20 | 20 |
| 4,000 | 40 | 20 | 20 | 20 |
| 5,000 | 40 | 20 | 20 | 20 |
| 6,000 | 40 | 20 | 20 | 20 |
| 7,000 | 40 | 20 | 12 | 12 |
| 8,000 | 40 | 20 | 12 | 12 |
| 9,000 | 40 | 20 | 12 | 12 |
| 10,000 | 40 | 18 | 11 | 11 |
| 11,000 | 40 | 20 | 12 | 12 |
| **Total** | **400** | **197** | **158** | **158** |

Each checkpoint includes 40 answerable and 24 unanswerable questions. The retrieved-text arm answered all 400 answerable queries exactly. The native arm answered 197/200 colors and 0/200 novel codes. On evidence written after the switch, the text and native arms answered 80/80 and 39/80 respectively. Both mixed arms answered 0/40 colors and 0/40 codes in that subset. Their correct answers came from pre-switch MPNet evidence. The selected frozen map produced zero exact-answer gain on this stream at 10 anchors.

The common empty prompt yielded 0/240 literal `unknown` completions, although the lexical layer abstained on all 240 empty lookups. Across the 320 questions with a specific wrong-time value to check, text produced that value zero times, native and mixed unaligned once each, and mixed aligned three times. The loss of payload accuracy after the switch is visible even with perfect lexical evidence selection on the sampled queries.

## Reproduction

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -m pcl.frozen_stream --work runs/frozen-stream-88022 --out runs/reproduced-frozen-stream
```

The command uses the local model caches, `results/e2/mpnet-projector.pt`, and the selected map and data in [the rendering study](VIEW_SEARCH.md). Use a new work directory for each run. The [result directory](../results/frozen_stream/) contains the compressed events, questions, retrieval ranks, and raw generations with token IDs. The report records exact counts by checkpoint, evidence epoch, field, and question cohort, and identifies the model revisions and inputs by digest.
