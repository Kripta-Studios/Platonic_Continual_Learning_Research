# Exact access-code memory

The offline CLI stores a four-digit ASCII string as a two-byte unsigned integer in big-endian order. The field type supplies the width at read time. For example, `0739` is stored as hexadecimal `02 e3` and formatted to four digits on retrieval. SQLite stores the subject, clock tick, event ID and index separately. Two bytes is the value payload size. A committed write is readable in a new process. Replacements append new versions. Retractions end the current value while preserving historical reads.

```powershell
$db = 'runs/new-exact-demo.sqlite'
python -m pcl.exact_codes --db $db write DEMO01 0739
python -m pcl.exact_codes --db $db ask DEMO01
python -m pcl.exact_codes --db $db write DEMO01 0071
python -m pcl.exact_codes --db $db ask DEMO01 --as-of 1
python -m pcl.exact_codes --db $db retract DEMO01
python -m pcl.exact_codes --db $db ask DEMO01
```

With a fresh database the first ask returns `{"status":"exact","tick":1,"completion":"0739"}`. The time-qualified ask still returns `0739` after replacement. The last ask returns `{"status":"no_active_record","completion":null}`.

## Study design

The stream study replays every access-code question from the frozen-reader stream. It writes the code payloads from the original event log to SQLite, closes and reopens the database, and reads only the event ID accepted by the original lexical retrieval. A missing accepted ID yields `unknown`. The archived literal-text, native MPNet and mixed-encoder comparisons use the same accepted evidence. Reported exact answers are rescored against the separately archived question labels.

The fresh study generates 64 new subjects and 128 write values, seeded so each of 32 leading-zero subjects has both an initial and a replacement leading-zero code. The other 32 subjects have two non-leading-zero codes each. The requested literal `0739` is assigned to the first write. The remaining values exclude all codes from E2, the view study and the frozen stream. The requested literal also appears in the frozen stream event log. The predetermined write plan supplies version labels to an independent scoring step. Each subject is checked in a newly opened connection immediately after writing, after replacement, historically at the write tick, after retraction, historically at the replacement tick and just before the write.

The deterministic readout decodes the persisted payload. The packed-to-Qwen arm reconstructs an evidence sentence from that readout for the frozen reader's ordinary text-embedding path. The full-text oracle uses the separately supplied literal label as evidence. Identical prompts across temporal queries and text arms share the same greedy output. The MPNet and Text-JEPA comparisons persist their original 768-dimensional E2 vectors in bfloat16 under the write ticks, reopen the database, and use the relevant E2 projector with the same frozen Qwen3-0.6B reader. All neural arms receive an empty evidence slot when no payload is eligible. The packed path is a symbolic hybrid. It persists exact digits at write time and changes neither encoder nor reader weights.

## Stream results

| Condition | Exact answer with accepted evidence | Correct no-evidence answer |
| --- | ---: | ---: |
| Packed payload | 200/200 | 120/120 |
| Archived canonical text | 200/200 | 0/120 |
| Archived native MPNet vector | 0/200 | 0/120 |
| Archived mixed vector, unaligned | 0/200 | 0/120 |
| Archived mixed vector, aligned | 0/200 | 0/120 |

Archived structured storage and lexical lookup also scored 320/320. The packed run used 10,500 bytes for 5,250 code payloads, excluding row and index metadata. Returning `unknown` when retrieval accepted no ID is a deterministic application rule. The frozen text reader succeeds with explicit evidence on this stream. [Report](../results/exact_codes/stream-report.json) and [per-question results](../results/exact_codes/stream-predictions.jsonl.gz).

## Learned four-position control

This separate control represents each write with four contextual vectors from frozen Text-JEPA. The encoder sees digits separated by spaces. The input field identifies the four ordered digit token boundaries at write time. It stores four 768-wide bfloat16 states, or 6,144 bytes of vector payload. It uses no global CLS vector. A single shared ridge map learns to project each state toward the corresponding frozen Qwen digit input embedding. Training uses the 256 E2 bootstrap code records, with no overlapping training and evaluation subject or complete code. The evaluator rejoins packed and learned studies by the same independently generated fresh plan. It also checks the literal `0793` on the same subject as `0739`. For the archived stream comparison, it persists the states for retrieved write events and evaluates them by the original accepted IDs. This is a fixed-retrieval diagnostic.

The direct readout supplies four continuous predicted embeddings to the normal decoder prompt at the digit positions. The decoder receives the question and subject-specific evidence template, with no test digits in either location. The nearest-prototype control selects the closest of ten frozen digit embeddings for each predicted vector and feeds the selected embeddings. The final-two-swap ablation permutes the two last continuous vectors. The zero ablation replaces the same four slots with zeros. An independent empty-evidence arm checks the stream questions for which retrieval accepted no ID. Causal text generation remains frozen in every case.

## Reproduction

Use a fresh SQLite filename for each study run.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $py -u -m pcl.exact_codes --db runs/exact-fresh-replay.sqlite study-fresh --device cuda --batch-size 32
& $py -u -m pcl.exact_codes --db runs/exact-stream-replay.sqlite study-stream
& $py -u -m pcl.learned_codes --db runs/exact-learned-replay.sqlite --device cuda --batch-size 32
```
