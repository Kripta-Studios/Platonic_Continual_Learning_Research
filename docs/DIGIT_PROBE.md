# E2 digit probe

## Protocol fixed before fitting

E2 produced zero exact four-digit code completions in both intact vector-conditioned reader arms. This post hoc diagnostic tests whether the stored MPNet and JEPA inputs support a simpler readout. It uses the two E2 vector caches and the existing E2 fact rows. It runs on CPU with at most two threads and requires no downloads.

Fit each arm independently on the 256 bootstrap code facts only. Verify each cache's complete ID sequence against the fact rows. Convert inputs to float64 and standardize each feature with its bootstrap mean and population standard deviation, assigning a scale of one to constant features. Fit four unweighted multinomial L2 logistic regressions, one per digit position, with scikit-learn's LBFGS solver, C=1, intercept enabled, tolerance 1e-8, max_iter=5000, and random_state=7. Reject fits hitting the iteration limit. Keep labels and predictions as strings, including leading zeroes. The baseline predicts the bootstrap majority digit at each position, resolving ties to the lowest digit. No MLP, tuning, validation split, or other readout is included.

Evaluate on all 256 held-out code facts clustered into 128 two-version subject pairs. For each arm, predict on the intact vectors and on wrong vectors using the same fitted probes. For the control, send each subject's versions to the matching versions of the next subject in lexicographic ID order, wrapping the last subject to the first. Verify both versions move together to a different subject, every vector is used exactly once, and no donor's code equals the intended code.

Report exact four-digit code hits, the four positional digit hit rates, mean digit hit rate, and the number of subject pairs yielding zero, one, or two exact code hits. Report paired intact-minus-majority and intact-minus-wrong differences on exact and positional accuracy and on mean digit accuracy, with exploratory percentile intervals from 10,000 resamples of the 128 subject pairs using NumPy default_rng(7251), sharing draws across contrasts. Report intact JEPA-minus-MPNet on the same metrics. No confirmatory decision threshold or multiple-testing adjustment applies. Per-subject audit rows will retain both versions, gold labels, vector IDs, donor labels, predictions, and success indicators.

The readout tests supervised linear accessibility on held-out subjects in this synthetic statement format. Digit accuracy and complete-string recovery answer different questions. Evidence of accessibility can narrow where to investigate the original reader chain, but this design cannot isolate the projector, decoder, training objective, decoding, or tokenization. A weak probe result would be inconclusive about what an alternative readout or more training data could recover. The follow-up reuses the E2 dataset and was prompted by its zero result.

## Results

All eight fits converged in 163–330 iterations. The original intact E2 readers recovered 0/256 exact code strings in each arm. The probes recovered two JEPA strings and zero MPNet strings. Each JEPA hit came from a different subject, and no probe recovered both versions of a held-out subject's code.

| Readout | Exact / 256 | Digit 1 / 256 | Digit 2 / 256 | Digit 3 / 256 | Digit 4 / 256 | Mean digit accuracy | Pairs with 0 / 1 / 2 exact hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bootstrap majority | 0 | 25 | 24 | 33 | 25 | 10.45% | 128 / 0 / 0 |
| JEPA intact | 2 | 132 | 48 | 69 | 71 | 31.25% | 126 / 2 / 0 |
| JEPA wrong vector | 0 | 25 | 24 | 28 | 33 | 10.74% | 128 / 0 / 0 |
| MPNet intact | 0 | 89 | 65 | 60 | 37 | 24.51% | 128 / 0 / 0 |
| MPNet wrong vector | 0 | 24 | 21 | 24 | 28 | 9.47% | 128 / 0 / 0 |

| Paired difference | Exact, pp [95% interval] | Mean digit, pp [95% interval] |
| --- | ---: | ---: |
| JEPA intact − majority | 0.78 [0.00, 1.95] | 20.80 [17.38, 24.32] |
| JEPA intact − wrong vector | 0.78 [0.00, 1.95] | 20.51 [17.68, 23.44] |
| MPNet intact − majority | 0.00 [0.00, 0.00] | 14.06 [10.74, 17.38] |
| MPNet intact − wrong vector | 0.00 [0.00, 0.00] | 15.04 [12.79, 17.38] |
| JEPA intact − MPNet intact | 0.78 [0.00, 1.95] | 6.74 [3.42, 9.96] |

Both encoders contain digit information that is linearly accessible on unseen subjects. JEPA's mean advantage over MPNet was largest at the first and fourth positions, while MPNet had higher second-position accuracy. Complete recovery remained rare even with supervision tailored to the output format. The results show where the original reader had information available in its inputs, while leaving its exact-string bottleneck unresolved.

The intervals are descriptive for these fitted probes and the fixed donor mapping. They do not account for refitting, alternative pair derangements, or new statement templates. A zero-width interval for a zero-hit contrast reflects the observed sample. With only 128 held-out subject pairs and two exact hits in this post hoc analysis, the exact differences remain inconclusive.

[Summary with per-position paired intervals](../results/digit_probe/summary.json) · [Raw paired predictions](../results/digit_probe/paired_predictions.jsonl) · [Source](../scripts/digit_probe.py)

The protocol section was recorded before fitting. The protocol-only file had SHA-256 `54c0f38a8de1328646da4014e5ffeefb4bdd1de30d87cda1d6d022302988c5a`. To reproduce with the E2 vector caches already present, run `python scripts/digit_probe.py` from the repository root in the existing study environment.
