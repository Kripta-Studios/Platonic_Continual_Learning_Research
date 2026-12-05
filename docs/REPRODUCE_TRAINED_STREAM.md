# Reproduce the training-view and continual-memory experiments

Run the commands from the repository root with the archived E2 reader projectors. The four encoder runs use the same local initialization, seed, examples and order. The generator provides 20,000 examples per arm. Each screen consumes 6,400 examples in 100 minibatches. Both training views of each sampled example participate in the update. The 300 view-selection correspondences and the 10 or 300 final map anchors serve different purposes. [Training protocol](TRAINED_VIEW_SEARCH.md)

```powershell
$py = (Resolve-Path '..\marine-echo-jepa\.venv\Scripts\python.exe').Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '3'
$initial = & $py -c "from pcl.models import checkpoint; print(checkpoint('jepa'))"
& $py -m pcl.trained_view_data runs/trained-study/data
foreach ($candidate in 'natural','lossy','slots','positions') {
    & $py -m pcl.objectives --model $initial --arm J1 --steps 100 --batch 64 --seed 7 --data "runs/trained-study/data/$candidate.jsonl" --output "runs/trained-study/$candidate"
    if ($LASTEXITCODE) { throw "Encoder training failed for $candidate" }
}
& $py -m pcl.trained_views --out runs/reproduced-trained-views
```

The scorer records its training-view decision before encoding the held-out worlds. Each test query in the description-bank experiment starts from the latent representation of an observed statement. The bank includes the true description and a conflicting description for the same subject. The separate temporal experiment starts from a question without a statement. Its retriever can see the unit identifier and filters by observation and effective time.

The following command uses the reproduced map, its matching local encoder and the published temporal event and question panels. The replay builds the index after each batch, checks every retrieved ID against the independently archived ranks, and writes the new encoder values to SQLite. For pre-switch records and empty inputs, it reuses the native reader's identical generation. A fresh working directory is required.

```powershell
& $py -m pcl.trained_replay --calibration runs/reproduced-trained-views --work runs/reproduced-trained-memory --out runs/reproduced-trained-replay
& $py -m pcl.slot_stream --work runs/reproduced-digit-memory --out runs/reproduced-digit-stream
```

The [frozen stream](FROZEN_STREAM.md) and [exact-code control](EXACT_CODES.md) have separate reproduction commands. For the raw runs behind the publication, use the hashes of the encoder weights in the trained-view report to identify the local checkpoints. Repeating GPU optimization with another runtime can produce different weights.

## Write and query an ordered four-vector memory

The following CLI uses the published digit map and the local frozen JEPA and Qwen checkpoints. SQLite stores four contextual vectors, an identifier, a version and a timestamp. At query time the map converts the four stored vectors into Qwen input embeddings. The typed interface requires a four-digit input and supplies its positions at write time. Retractions produce a structural abstention.

```powershell
& $py -m pcl.slot_cli --db runs/example-slots.sqlite write unit-A 0739
& $py -m pcl.slot_cli --db runs/example-slots.sqlite ask unit-A
& $py -m pcl.slot_cli --db runs/example-slots.sqlite write unit-A 0793
& $py -m pcl.slot_cli --db runs/example-slots.sqlite ask unit-A
& $py -m pcl.slot_cli --db runs/example-slots.sqlite ask unit-A --as-of 1
& $py -m pcl.slot_cli --db runs/example-slots.sqlite retract unit-A
& $py -m pcl.slot_cli --db runs/example-slots.sqlite ask unit-A
```
