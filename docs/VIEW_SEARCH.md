# Frozen-encoder view and alignment study

The direction is released Text-JEPA into the frozen E2 MPNet projector and frozen Qwen3-0.6B reader. The MPNet reference uses the canonical E2 rendering. Compare these four inference-time renderings of the same subject, field and value:

| Name | Template |
| --- | --- |
| canonical | The {field} of unit {subject} is {value}. |
| subject_first | Unit {subject} has {field} {value}. |
| value_first | {value} is the {field} recorded for unit {subject}. |
| field_record | Unit {subject}. Recorded {field}: {value}. |

With seed 29831, draw 300 balanced anchor pairs, 300 balanced selection pairs and 256 held-out pairs (128 per family). Every subject occurs once. Complete codes are sampled without replacement after excluding all archived E2 codes. The first ten anchors contain five from each family and are a subset of the larger, 300-anchor reference. All arms use the E2 held-out question form and greedy exact-answer scoring after whitespace stripping. The families are colors and complete four-digit codes. The reader receives only the vector and question.

Fit ridge maps separately per view and budget. Multiply the JEPA coordinates by the ratio of MPNet to JEPA centered anchor RMS, then fit the existing centered ridge with identity prior and penalty 0.1. The ten-anchor mapped view selection maximizes validation exact accuracy, pooling the two equally sized families. Break ties with mean paired cosine to native MPNet and then the order above. Fix the selected candidate before generating held-out answers. Report canonical and selected with raw unadapted JEPA vectors, ten-anchor maps, and 300-anchor maps, plus the native MPNet reference. Raw vectors enter the MPNet projector with its original center and gain. Thus map effects include the fitted centering and rescaling. Report Wilson 95% score intervals, paired stratified bootstrap percentile intervals for accuracy differences, and per-example raw generation and cosine (10,000 draws, seed 29832; fixed fitted maps and validation choice).

The neural model weights are frozen across arms. The study changes how a record is written at inference time. The paper's view-trained encoders change neural weights using training views. This study measures compatibility with one fixed reader and alignment protocol.

## Results

The value-first rendering won validation with 37/300 exact answers, followed by subject-first with 32/300, field-record with 29/300 and canonical with 25/300. All validation successes came from colors.

| Held-out arm | Exact colors | Exact novel codes |
| --- | ---: | ---: |
| Native MPNet | 125/128 | 0/128 |
| JEPA canonical, raw | 0/128 | 0/128 |
| JEPA value-first, raw | 0/128 | 0/128 |
| JEPA canonical, 10 anchors | 6/128 | 0/128 |
| JEPA value-first, 10 anchors | 3/128 | 0/128 |
| JEPA canonical, 300 anchors | 47/128 | 0/128 |
| JEPA value-first, 300 anchors | 96/128 | 0/128 |

At the ten-anchor selection budget, value-first was 2.3 percentage points below canonical on held-out colors (paired 95% interval −7.0 to +2.3 points). At 300 anchors, value-first was 38.3 points ahead of canonical (29.7 to 46.9 points), and 22.7 points below native MPNet (−30.5 to −15.6 points). Every held-out code result was zero, with a Wilson 95% upper bound of 2.9%. The intervals are conditional on the fitted maps and particular anchor draw. The centered fits had effective ranks of 9 and 299 at the ten- and 300-anchor budgets. The outcome supports an input-rendering benefit for colors at the larger budget and leaves low-anchor migration and exact novel code recovery unresolved.

## Reproduction

From the repository root, use the local research Python environment and cached checkpoints.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $py -u -m pcl.view_search --out runs/view-search-replay
```

[Run manifest](../results/view_search/manifest.json) records model revisions, source and artifact hashes, seeds, device, and batch size. [Facts](../results/view_search/facts.jsonl) preserves all three splits and the order used to choose the first ten anchors. [Selection](../results/view_search/selection.json) gives each candidate's validation metrics. [Report](../results/view_search/report.json) records held-out intervals and paired contrasts. The four validation and seven test JSONL files contain the rendered input, original question, completion, generated token IDs, correctness and cosine for each example. The four NPZ exports contain the affine matrix and offset for the canonical and selected views at each budget. Apply them as `x @ matrix + offset` to raw Text-JEPA vectors and convert to float32 before using the E2 MPNet projector.
