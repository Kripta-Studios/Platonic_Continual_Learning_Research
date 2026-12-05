# Development gate for the transferable reader

Before attempting another alignment study, measure exact two-version readout on the *native* pooled representations with a larger supervised bootstrap than the earlier 256-record probe. This is a new bounded development diagnostic. The original E2 and stream scores remain separately reported.

Generate 4,096 unique synthetic four-digit catalog values, each assigned to a different unit, using two natural training phrasings. Freeze two reader families before evaluating: a linear ridge readout trained on 256 or all 4,096 rows, and a one-hidden-layer reader trained on all 4,096 for 20 fixed epochs. Both predict four digit positions from the same **single** pooled BF16 vector. They query no encoder or text at read time. Fit centering and feature scales on training examples only. Use frozen native MPNet and the published JEPA. Use the same code/subject splits, order and evaluation templates for both encoders. A full supervised code is disjoint across training and evaluation. Split before training, fix seed 541033; no choice of hyperparameters using this evaluation.

The held-out panel uses 64 distinct subjects per rendering with two versions each, differing by a transposition of unequal digits. Each rendering includes 16 leading-zero subject pairs. There are three renderings: the canonical training syntax and two reserved phrasings. Score all 384 records and 192 two-version subjects, with per-rendering counts. Score a paired wrong-vector control. The council's proposed native gate is at least 90% of subjects with both values exactly recovered; require it in each rendering for a cross-rendering reader. Failing this pilot keeps follow-up training of a multi-writer alignment system gated. The known positive four-slot writer is a different representation.

## Native development results

The expanded single-vector probe missed the gate. Below, each entry counts subjects for which **both** the original code and its transposition were recovered, out of 64 subjects per rendering. The source field is a fictional catalog number. These subjects and training data are distinct from the temporal stream inversion study.

| Encoder / readout | Canonical | Reserved inventory wording | Reserved field wording |
|---|---:|---:|---:|
| MPNet, ridge 256 | 0 | 0 | 0 |
| MPNet, ridge 4,096 | 19 | 0 | 0 |
| MPNet, MLP 4,096 | 11 | 1 | 0 |
| JEPA, ridge 256 | 0 | 0 | 0 |
| JEPA, ridge 4,096 | 0 | 0 | 0 |
| JEPA, MLP 4,096 | 0 | 0 | 0 |

MPNet ridge trained on 4,096 records improved canonical individual answers from 13/128 to 55/128 compared with its 256-record fit. It reached 8/128 and 0/128 on the two reserved phrasings. JEPA ridge at 4,096 reached 2/128, 0/128 and 0/128. Generation of new multi-writer training runs stayed gated. [Raw predictions and report](../results/native_gate/) · [Reproduce the CPU gate](../pcl/native_gate.py)

## Archived matched view controls

We also recomputed the two-by-two comparison on the prior five held-out worlds using the raw direct-reader completions. This is post hoc and uses the existing models. For colors, the native MPNet reader got both versions correct for 108/120 subjects. Without a map the natural and selected training views both scored 0/120. At 300 identical anchors the figures were 34/120 for natural and 32/120 for selected. The selected-minus-natural interaction was −1.67 percentage points (paired world/subject bootstrap 95% interval −6.67 to +2.50). The map restored some color readout in each arm. These observations provide no positive selection effect on this endpoint. For exact codes every cell, including native MPNet, was zero. [Factorial readout](../results/native_gate/archived-view-factorial.json)
