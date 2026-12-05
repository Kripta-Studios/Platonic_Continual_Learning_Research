# Local latent memory

The [serving smoke check](../results/cli-smoke.json) replays an existing E2 record. After writing the green color for EC000, a separate process loaded the compact vector and the published MPNet projector and generated `green`. Retraction advanced the clock to 2. A subsequent current query returned `no_active_record`.

Run from the repository root in an environment with PyTorch and Transformers. On the study workstation use the Python interpreter in the [runtime guide](RUNTIME.md). The CLI uses the published E2 projector and the existing local MPNet and Qwen snapshots. Use `--arm jepa` to select the JEPA projector and encoder. The default `--device auto` uses CUDA when available. Put `--device cpu` before the subcommand to force CPU.

Use a fresh SQLite path for this example. The first write returns tick 1.

```powershell
$py = (Resolve-Path '..\marine-echo-jepa\.venv\Scripts\python.exe').Path
& $py -m pcl.memory_cli --help
& $py -m pcl.memory_cli --db demo.sqlite write DEMO01 color "The color of unit DEMO01 is blue."
& $py -m pcl.memory_cli --db demo.sqlite write DEMO01 color "The color of unit DEMO01 is green."
& $py -m pcl.memory_cli --db demo.sqlite ask DEMO01 color
& $py -m pcl.memory_cli --db demo.sqlite ask DEMO01 color --as-of 1
& $py -m pcl.memory_cli --db demo.sqlite retract DEMO01 color
& $py -m pcl.memory_cli --db demo.sqlite ask DEMO01 color
```

Use a case-sensitive unit identifier and one of two fields. `color` accepts blue, green, red, orange, purple, yellow, black and white. For `"access code"`, use a synthetic four-digit string including any leading zeroes, as in `"The access code of unit DEMO01 is 0042."`. Write evidence in the exact sentence form shown.

Each write keeps the supplied evidence with a 768-element bfloat16 vector and a database tick. An ask selects the latest event for the exact subject and field at or before the requested tick. A retraction hides the key from that tick until a new write. Historical queries can still select earlier events. SQLite retains the original sentences after retraction.

An ask sends the selected vector and the generated question to the frozen reader. `unverified` means the reader returned a nonempty completion within its token budget. `incomplete` indicates an empty or truncated completion. `no_active_record` means the exact key has no eligible write or its latest event is a retraction. The published MPNet reader matched 230 of 256 held-out color answers, and the JEPA reader matched 112. Both matched 0 of 256 held-out code answers. Use codes to exercise storage and retrieval mechanics. [E2 results](../results/e2/summary.json)
