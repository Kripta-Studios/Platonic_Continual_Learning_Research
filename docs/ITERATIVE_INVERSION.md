# Budgeted iterative recovery from pooled synthetic code vectors

The diagnostic shares the [exhaustive study's preselected subjects](../results/global_inversion/cohort.json). Twelve subjects contribute 20 archived answerable queries, with historical versions and leading zeros represented. The native MPNet lane uses its original stored bfloat16 vectors. Canonical Text-JEPA uses re-encoded evidence for those same questions. The value-first lane uses only archived, post-switch Text-JEPA payloads for selected subjects. The two canonical lanes also report a separate `0739`/`0793` fixture under one opaque identifier. These researcher-known fixture labels are excluded from aggregate pilot effects. The fixed, synthetic corpus is checked by digest. The [exhaustive report](../results/global_inversion/report.json) also evaluates the original frozen E2 projectors on the same payloads.

Fit on the 256 E2 bootstrap codes, which the synthetic stream excludes. A shared ridge probe maps one pooled vector to four ten-way digit scores. Its independent positional argmax is a direct reader with zero candidate re-encodings. A second ridge probe learns from target-minus-hypothesis vectors and the guessed digits. For each training code, four perturbed hypothesis records preserve the target subject while changing one or two digits. Sources are rounded to bfloat16 and normalized before fitting and scoring. The fit is separate from the timed reads.

Both search arms begin with the 16 highest-scoring digit combinations under the positional probe. They encode those hypotheses in the frozen encoder and rerank against the persisted target. The two best candidates seed the next round. The learned arm prioritizes single-digit substitutions and transpositions with its residual-conditioned probe and can add its four highest-scoring corrected combinations for each parent. The edit control uses the same initial probe, beam, encoder and cosine feedback with a fixed local edit order. Both arms re-encode proposed text and retain the best observed cosine, breaking exact ties by the lexical code. They score at most 64 unique hypotheses per question and report at 16, 32 and 64. If a local frontier runs out, the arms take their next highest initialization scores. A priority queue ranks the high-scoring digit combinations from their position scores. The measured hypothesis counts cover actual re-encodings and cosine comparisons.

The same-render search uses the subject, writer and write-time evidence template. The report treats those as oracle inputs. Measured batched recovery can reuse a previously encoded hypothesis for the same subject during one run. Isolated recovery repeats each query without cross-query reuse, and reports the median and 95th percentile of real wall durations. Timers capture on-demand encoder work independently of the exhaustive score banks. Complete evaluation labels enter only the offline scoring and subject-cluster contrasts.

The bounded pilot precedes any new-render expansion. Following the [council decision](CONSEJO_INVESTIGACION.md), an exploratory subject-weighted improvement of at least ten points over the best equal- or lower-budget control on either canonical lane would motivate an independent evaluation on at least 64 new subjects and multiple held-out renderings. An expansion would freeze the candidate rendering and learned parameters before exposing the new write templates. The gate requires a subject-paired 95% lower confidence bound above zero and a practical gain of ten points at a maximum of 64 scored hypotheses. Gate evaluation requires the independent expansion.

The closed-loop method is inspired by the sequence of correction, re-encoding and comparison in Vec2Text. Here a small ridge digit correction generates proposals for four-digit synthetic codes. [Vec2Text paper](https://aclanthology.org/2023.emnlp-main.765/)

## Known-template pilot results

| Pooled representation | Published projector | Positional probe | Fixed edits, 64 | Learned correction, 64 | Exhaustive, 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native MPNet | 0/20 | 0/20 | 1/20 | 14/20 | 20/20 |
| Canonical Text-JEPA | 0/20 | 0/20 | 2/20 | 12/20 | 20/20 |
| Archived value-first Text-JEPA | 0/4 | 0/4 | 0/4 | 3/4 | 4/4 |

Learned correction recovered 8/8, 7/8 and 1/2 leading-zero answers, respectively. Fixed edits recovered 1/8, 2/8 and 0/2. At 32 hypotheses the learned arm recovered 6/20, 4/20 and 2/4. The shared 16-hypothesis stage scored zero in each lane. The canonical MPNet fixture decoded both `0739` and `0793` exactly at 64 hypotheses. Canonical Text-JEPA returned `0339` and `0793` at that budget. Exhaustive ranking recovered both values in both canonical lanes. [Exhaustive report](../results/global_inversion/report.json)

On the 12 subjects, the mean subject-level gain over fixed edits was +69.4 points for MPNet (95% paired bootstrap +45.8 to +90.3) and +52.8 points for canonical Text-JEPA (+31.9 to +75.0). Both passed the exploratory trigger for a held-out rendering evaluation. [MPNet](../results/iterative_inversion/mpnet-native-report.json) · [Canonical JEPA](../results/iterative_inversion/jepa-canonical-report.json) · [Archived JEPA](../results/iterative_inversion/jepa-value_first-report.json)

| Pooled representation | Batched physical encodes at 64, edits / learned | Batched wall seconds, edits / learned | Isolated median seconds, edits / learned |
| --- | ---: | ---: | ---: |
| Native MPNet | 1,215 / 1,253 | 1.58 / 1.91 | 0.277 / 0.281 |
| Canonical Text-JEPA | 1,234 / 1,239 | 1.94 / 2.14 | 0.257 / 0.255 |
| Archived value-first Text-JEPA | 256 / 256 | 0.51 / 0.51 | 0.277 / 0.272 |

Each canonical batched arm compared 1,408 hypotheses across the 20 questions and two fixture reads. The value-first arm compared 256. Isolated runs physically encoded all 64 per question. Times include proposal generation, re-encoding and comparison. They exclude one-time fitting and previously completed storage and retrieval.

## Independent held-out write renderings

The catalog uses seed 45172 to fix 64 new opaque subjects, with 32 leading-zero codes and 32 other codes. Complete codes exclude the frozen stream, E2, view study and paired fixture. Every subject and code is separately written using each of these three new templates.

- `For unit {subject}, the recorded access code is {value}.`
- `Unit {subject} uses {value} as its access code.`
- `{subject} — access code {value}.`

The controls and learned correction keep the original E2 canonical candidate renderer across all three panels. Each reader receives the same stored pooled vector and subject metadata for a given test. The latent reader's fit still uses only E2 bootstrap records. The held-out write template does not enter the proposal or encoding path at read time. The pooled gate averages paired effects across the three templates within each of the 64 subjects and bootstraps subjects. Template-specific effects are also reported. [Frozen held-out design](../results/iterative_inversion/heldout-design.json)

### Held-out rendering results

| Encoder | Held-out write rendering | Positional probe | Fixed edits, 64 | Learned correction, 64 |
| --- | --- | ---: | ---: | ---: |
| MPNet | Subject-fronted | 0/64 | 0/64 | 0/64 |
| MPNet | Uses-as evidence | 0/64 | 1/64 | 3/64 |
| MPNet | Field label | 0/64 | 0/64 | 1/64 |
| Text-JEPA | Subject-fronted | 0/64 | 1/64 | 1/64 |
| Text-JEPA | Uses-as evidence | 0/64 | 0/64 | 0/64 |
| Text-JEPA | Field label | 0/64 | 0/64 | 0/64 |

MPNet gained 1.56 points over fixed edits across the three held-out templates (95% paired subject interval 0.00 to +3.65). The per-template gains were 0, +3.13 and +1.56 points. Text-JEPA's learned correction tied fixed edits overall and within each template. MPNet's learned arm recovered 1/96 leading-zero targets and Text-JEPA's 0/96. Both missed the prespecified gate. [MPNet](../results/iterative_inversion/heldout-mpnet-report.json) · [Text-JEPA](../results/iterative_inversion/heldout-jepa-report.json)

On the GPU, learned correction took 16.64 seconds for MPNet and 17.17 seconds for Text-JEPA across the 192 reads, or 87 and 89 ms per question when batched. Fixed edits took 15.52 and 15.22 seconds, or 81 and 79 ms per question. Each method physically re-encoded 12,288 hypotheses per encoder across that catalog. These timings start with stored vectors and cover the reader's work. The end-to-end text-relative efficiency gate requires a separate timed comparison.

## Post-hoc paired canonical-write control

After the primary results, the same held-out subjects and complete values were selected for a canonical-write control to check whether the larger catalog alone explained the drop. The frozen readers, proposal renderer and budgets remain the same. The canonical read for each subject is compared with that subject's mean across the three reserved write templates. Paired bootstrap intervals resample all 64 subjects. This supplemental diagnostic is separate from the preregistered gate.

| Encoder and method | Canonical write | Reserved writes | Canonical gain in points, paired 95% interval |
| --- | ---: | ---: | ---: |
| MPNet, learned correction | 41/64 | 4/192 | +61.98 [50.00, 73.96] |
| Text-JEPA, learned correction | 28/64 | 1/192 | +43.23 [31.25, 55.73] |
| MPNet, fixed edits | 3/64 | 1/192 | +4.17 [0.00, 9.38] |
| Text-JEPA, fixed edits | 3/64 | 1/192 | +4.17 [0.00, 9.38] |

The same cases were much easier for learned correction when the target was written in the renderer used to generate hypotheses. This comparison controls the subject and value distribution for the chosen synthetic catalog. Its paired effects describe these specific templates and frozen readers. The primary transfer gate remains failed. [MPNet](../results/iterative_inversion/posthoc-canonical-mpnet-report.json) · [Text-JEPA](../results/iterative_inversion/posthoc-canonical-jepa-report.json)

## Reproduction

Recreate the frozen-stream SQLite store as described in the [exhaustive study](GLOBAL_INVERSION.md) and use the local checkpoint cache.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -u -m pcl.iterative_inversion
python -u -m pcl.heldout_inversion --encoder mpnet
python -u -m pcl.heldout_inversion --encoder jepa
python -u -m pcl.canonical_inversion_control
```

Per-query hypotheses, actual encoder costs and cohort summaries are written under `results/iterative_inversion`.
