# Platonic continual learning research

Can a frozen language model recover the exact value of a newly written fact after thousands of memory updates? This repository implements a versioned factual store, temporal retrieval, frozen Qwen readers, and a validation search over the positive examples used to train four JEPA encoders.

**Documentación en español.** La [memoria técnica del estudio](docs/MEMORIA_TECNICA.md) describe la arquitectura, qué se entrenó y cuándo, los resultados por experimento, sus límites y cómo comprobarlos desde el repositorio.

## Continual memory after 10,000 mutations

With the subject and writing template known, exhaustive comparison recovered 20/20 synthetic code answers from the same native MPNet payloads that Qwen read with zero exact matches. A learned iterative reader recovered 14/20 with 64 candidate evaluations. Tested on three unseen writing templates for 64 new subjects, it recovered 4/192, compared with 1/192 for fixed edits. Canonical JEPA yielded 12/20 with the learned iterative reader and 1/192 under the unseen templates. [Council experiments and interpretation in Spanish](docs/RESULTADOS_CONSEJO.md) · [Independent audit](docs/COUNCIL_EXECUTION_AUDIT.md)

The four-position contextual reader recovered 200/200 four-digit answers on the full synthetic stream, including 19 with leading zeros. Each four-position payload occupies 6,144 bytes and uses known digit boundaries at ingestion. The two-byte typed control also recovered every queried value. [Council decision](docs/CONSEJO_INVESTIGACION.md) · [Raw positional results](results/slot_stream/report.json)

Starting from 1,000 records, the system ingested 7,500 insertions, 2,000 replacements and 500 retractions. A question-driven lexical retriever recovered all 400 answerable records and rejected all 240 empty lookups in the sampled panel. With the retrieved text, frozen Qwen answered 400/400. With a single pooled MPNet vector, it answered 197/200 colors and 0/200 four-digit codes. The panel includes protected old facts and historical versions. Each question provides the exact unit identifier. [Research findings in Spanish](docs/CONTINUAL_FINDINGS_ES.md) · [Per-episode results](docs/FROZEN_STREAM.md) · [Training-view protocol](docs/TRAINED_VIEW_SEARCH.md) · [Reproduction](docs/REPRODUCE_TRAINED_STREAM.md)

## External temporal evaluation

On an external, change-enriched OAKS-B panel covering eight previously unseen streams, the frozen decoder answered 26/128 with retrieved text, 16/128 with global latent prefixes and 16/128 with hybrid evidence. On the first query after a labeled change the counts were 8/32, 3/32 and 4/32. In 18 transitions the shared retriever supplied identical inputs on both sides of different gold answers. The hybrid failed the accuracy and latency criteria relative to text. [External experiment](docs/OAKS_PILOT.md) · [Evidence audit](docs/OAKS_SUPPORT_AUDIT.md)

## Initial oracle-reader pilot

| Evidence given to frozen Qwen3-0.6B | Color answers correct | Subjects correct before and after a color replacement | New four-digit codes correct |
| --- | ---: | ---: | ---: |
| Oracle text | 256/256 | 128/128 | 256/256 |
| MPNet vector | 230/256 | 104/128 | 0/256 |
| Released JEPA vector | 112/256 | 19/128 | 0/256 |
| Empty evidence | 0/256 | 0/128 | 0/256 |

Both readers followed familiar color values better with intact evidence than with wrong-value vectors. Neither recovered a single unseen complete code through the latent prefix. MPNet missed the predeclared temporal promotion gate by one answer. These conclusions apply to the tested eight-slot interface, oracle retrieval and one reader training seed. The study also measures how easily lexical overlap and unchanged temporal labels can inflate aggregate scores. [Results and controls](docs/RESULTS.md) · [Independent review](docs/REVIEW.md) · [Reproduction](docs/REPRODUCTION.md)

![Factual discrimination across eight field types and exact answers from frozen Qwen](results/factual_fidelity.png)

A separate same-initialization screen adapted BERT on 20,000 bootstrap facts. At 800 updates, fact-preserving LeJEPA scored 49.61% and contrastive training scored 50.74% on 2,560 lexical-balanced assignment tests. The paired difference was −1.13 percentage points (95% interval −5.23 to +2.77), below the proposed three-point improvement at its upper limit. [Matched-objective results](results/objectives-800/summary.json)

## Reproduce the pilot

To write a fact, query the frozen reader, retract a record or query an earlier version, use the [local memory CLI](docs/USAGE.md). It stores evidence and a compact vector in SQLite and passes only the selected vector and question into the latent reader.

The experiments load already available local snapshots and make no network requests for weights. On the study workstation use the neighboring environment verified in [the runtime guide](docs/RUNTIME.md). Elsewhere, supply a compatible PyTorch environment with transformers, huggingface-hub, scikit-learn, threadpoolctl and NumPy. Matplotlib is needed only for the figure. Use the same revisions for direct replication. Local checkpoint directories can be supplied through `PCL_JEPA` (the `text_jepa` subfolder), `PCL_MPNET` and `PCL_QWEN`. Otherwise the loaders resolve existing snapshots from the Hugging Face cache.

```powershell
$py = (Resolve-Path '..\marine-echo-jepa\.venv\Scripts\python.exe').Path
$env:HF_HUB_OFFLINE = '1'
& $py -m pytest -q
& $py -m pcl.e1 --out runs/e1
& $py -m pcl.reader --stage p0 --out runs/p0
& $py -m pcl.reader --stage p0 --conditioning center-rms --out runs/p0-calibrated
& $py -m pcl.reader --stage e2 --p0 runs/p0-calibrated --out runs/e2
& $py -m pcl.stream --seed 20261205 --partition pilot --output runs/stream
```

Use a new output directory for each run. P0 trains on 32 calibration facts. E2 uses new subjects and a held-out question formulation to test eight familiar colors and previously unseen four-digit strings. Each question is evaluated twice with different authoritative values. Oracle text, empty evidence, wrong-value vectors and obsolete vectors help distinguish successful factual transmission from guessing. The frozen decoder is checked by parameter digest across training. The public E2 artifacts include the two small projector checkpoints and their vector caches. Full encoder and decoder checkpoints stay local.

## Study design and source

| Document | Contents |
| --- | --- |
| [Fase 2: implementación y resultados](docs/PHASE2_EXECUTION_ES.md) | Migración entre codificadores, lectura de colores, memoria temporal y mediciones de hardware |
| [Implementation plan](docs/IMPLEMENTATION.md) | Component boundaries, phased execution and audit requirements |
| [Methods](docs/METHODS.md) | Splits, estimands, controls and thresholds |
| [Binding-swap follow-up](docs/BINDING_SWAP.md) | Paired two-binding evaluation that holds lexical overlap constant |
| [Temporal pilot](docs/TEMPORAL_PILOT.md) | Criteria for running a frozen reader on writes and replacements |
| [Memory protocol](docs/MEMORY.md) | Versioning, replay, retrieval, migration and external validation |
| [Adaptation](docs/ADAPTATION.md) | Matched objectives and anchor-based correction |
| [Objective budgets](docs/OBJECTIVE_BUDGET.md) | Fixed comparisons at 100 and 800 encoder updates |
| [Digit probe](docs/DIGIT_PROBE.md) | Per-position readout of unseen codes and wrong-vector controls |
| [External audit](docs/EXTERNAL_AUDIT.md) | Changing versus unchanged answers in OAKS-BABI |
| [Run ledger](docs/RUN_LEDGER.md) | Calibration repairs, provenance, scope and gated experiments |
| [Supplied proposal](proposal/README.md) | Original research design, references and archive checksums |

