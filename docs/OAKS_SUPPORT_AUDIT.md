# Blind audit of evidence for simple changes

Before inspecting any Qwen generations or released gold values for the test panel, inspect the retrieved sentences in temporal order and the matching subject or object events in the visible curated source prefix. Take every simple-facts question at its preselected changed observation, one per held-out stream. Identify the last visible qualifying event (last drop, last acquisition or latest personal movement), record the answer implied by that event, and check its ID is retrieved. Compare to the released alias labels only after recording these eight decisions. This checks sufficiency relative to the available curated history. It cannot certify completeness relative to unseen data.

| Question | Cutoff | Last qualifying source event | Implied answer |
|---|---:|---|---|
| OAKSB04_q006 | 31 | OAKSB04/28/1 | Marinth |
| OAKSB05_q004 | 57 | OAKSB05/51/2 | Serava |
| OAKSB06_q007 | 54 | OAKSB06/52/1 | Danvion |
| OAKSB07_q007 | 16 | OAKSB07/16/1 | Serava |
| OAKSB08_q001 | 63 | OAKSB08/52/1 | Latticewood Garden |
| OAKSB09_q005 | 19 | OAKSB09/17/1 | Marinth |
| OAKSB10_q008 | 13 | OAKSB10/13/1 | Serava |
| OAKSB11_q002 | 14 | OAKSB11/14/3 | Moondrop Bathroom |

All eight source event IDs were among the three retrieved IDs. The audit inspected the manifest for retrieval and the curated prefix for witness identification. It did not use this information to change the retriever, prompt, scorer or selected test panel.

After freezing the table, comparison with the released aliases gave seven matches out of eight. Each witness sentence was also found in its stated raw chunk. In OAKSB11 at cutoff 14, the source contains a movement to Larkhaven Bedroom followed in the same chunk by a movement back to Moondrop Bathroom. Both movements were retrieved. The released label accepts Larkhaven Bedroom. The primary metric retains that released label. A failure on this case by itself cannot establish a memory failure.

For 18 of the 32 selected answer changes, all evidence IDs stayed the same between the preceding and changed observations; for all 18 the highest-ranked ID also stayed the same. The question and evidence timestamps in the prompt stayed fixed. All three evidence routes therefore presented identical reader inputs before and after the labeled change. With disjoint accepted answers, a deterministic reader can get at most one side of each such pair correct. This makes 14/32 an upper bound on **pairs correct on both sides** in this panel for these routes. The upper bound does not apply to accuracy on the changed observation alone. [Witnesses and pair-by-pair checks](../results/oaks_pilot/support-audit.json)

As an exploratory cross-check, we defined three one-hop rules from the four development streams: update a person's location on movement, or update an object's last acquiring/dropping person on the corresponding event. The tracker consumes all curated sentences in source order. It reads no question labels when updating state and reports unknown until the first matching event. Its answers matched released aliases on 2,596 of 3,767 observations for all 58 simple questions on the eight held-out streams. It matched 294/446 changes; on 44 changes its answer was the previous released alias. This is agreement for this exact parser, source representation and released chronology. It does not adjudicate every disagreement or establish an oracle for the benchmark. [Tracker](../pcl/oaks_simple_state.py) · [Scores](../results/oaks_pilot/simple-state-report.json)
