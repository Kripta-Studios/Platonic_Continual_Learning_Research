# Reproducing the published runs

Run commands from the repository root. Set `$py` and offline mode as described in the [runtime guide](RUNTIME.md). The published tree under `results/` contains evidence and selected small reader weights. Use a separate `runs/` tree for replication. Use `python scripts/verify_results.py` to check the published files without loading any model. The recorded GPU dependency versions are in [requirements-study.txt](../requirements-study.txt).

## Fidelity and reader

```powershell
& $py -m pcl.e1 --out runs/e1
& $py -m pcl.binding_swap --out runs/binding_swap
& $py -m pcl.reader --stage p0 --out runs/p0
& $py -m pcl.reader --stage p0 --conditioning center-rms --out runs/p0-calibrated
& $py -m pcl.reader --stage e2 --p0 runs/p0-calibrated --out runs/e2
& $py -m pcl.reader_analysis --e2 runs/e2 --out runs/e2-contrasts.json
```

The raw P0 and normalization-repair attempts each have a corresponding source snapshot. Run manifests identify their exact bytes. The scientific E2 comparison uses the repaired P0 settings for both arms. Its saved projector includes the centering and scale buffers. Load it using `Projector.load_checkpoint`. Fit statistics only on bootstrap records. Four-digit codes are strings throughout scoring, including leading zeroes.

## Temporal selection and reader behavior

```powershell
& $py -m pcl.stream --seed 20261205 --partition pilot --output runs/stream
& $py -m pcl.retrieval --stream runs/stream --method bm25 --out runs/bm25
```

The stream emits events, query panels and admissible supporting records. The additional retriever accepts `mpnet` or `jepa` to select checkpoint keys while retaining the same time eligibility and structured scorer. Each conditional neural temporal run uses two separate Python processes, with the second reopening and updating the original store. For every qualifying color arm, substitute its name below.

```powershell
& $py -m pcl.temporal_reader --e2 runs/e2 --arm $arm --work runs/temporal --phase initial
& $py -m pcl.temporal_reader --e2 runs/e2 --arm $arm --work runs/temporal --phase replacement
& $py -m pcl.transfer --e2 runs/e2 --out runs/transfer
& $py -m pcl.profile_reader --e2 runs/e2 --out runs/profile
```

Transfer and profiling select the reference arm according to the predeclared gate. The profile includes one CPU-to-GPU vector copy and generation per latent query; model loading and encoding are timed separately. Oracle selection gives all arms the right supporting record.

## Matched objective screen

Set `$bertPath` to the cached released `text_jepa` directory. All arms in this screen start from that exact checkpoint. Execute GPU training jobs sequentially.

```powershell
& $py -m pcl.prepare_views runs/objectives/bootstrap.jsonl
foreach ($arm in 'C0','C1','J1','Jbad') {
    & $py -m pcl.objectives --model $bertPath --arm $arm --data runs/objectives/bootstrap.jsonl --output "runs/objectives/$arm" --steps 100 --batch 64
    if ($LASTEXITCODE) { break }
}
& $py -m pcl.objective_score --models runs/objectives --out runs/objective-scores
```

The C0 arm performs zero optimizer updates and can be saved on CPU. The evaluation loads each saved encoder, normalizes final-layer CLS vectors, and applies identical paired comparisons. Report training-seed and test-world variability separately.

## External chronology and figure

The [external audit](EXTERNAL_AUDIT.md) identifies the OAKS-BABI input revision. With that file present, the audit uses only the Python standard library. The results figure is generated from JSON summaries using matplotlib. On the study workstation the neighboring `Infraestructure_Projects/.venv` provides it.

```powershell
& $py -m pcl.external_audit --input runs/external/oaks-b.json --out runs/external/audit.json
& '..\Infraestructure_Projects\.venv\Scripts\python.exe' -m pcl.plot_results
& $py -m pytest -q
```

