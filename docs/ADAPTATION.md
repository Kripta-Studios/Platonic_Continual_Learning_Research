# Controlled encoder adaptation and interface migration

Use the same local BERT checkpoint directory for every objective arm. A fresh ordinary BERT-base initialization is the proposal's preferred control. Starting all arms from a released JEPA checkpoint instead tests subsequent adaptation of that checkpoint. Declare the starting revision and keep its interpretation in the resulting report.

Generate the bootstrap views once. Each row has an opaque subject, typed field and value, two complete renderings and one deliberately incomplete rendering. The present generator covers colors, voltages and identifiers. It does not cover every proposed family.

```powershell
& $py -m pcl.prepare_views runs/bootstrap.jsonl
foreach ($arm in 'C0','C1','J1','Jbad') {
    & $py -m pcl.objectives --model $bertPath --arm $arm --data runs/bootstrap.jsonl --output "runs/objective-$arm"
    if ($LASTEXITCODE) { break }
}
```

All trained arms use a shared encoder, 256-wide projection head with a 128-dimensional output, and two views per sampled record. C1 uses symmetric cross entropy of cross-view cosine similarities. J1 and Jbad minimize squared distance to the two-view centroid with weight 0.95 and an Epps–Pulley sliced Gaussian discrepancy with weight 0.05. Random unit directions and trapezoidal integration approximate the discrepancy in float32. These hyperparameters specify a local LeJEPA-style implementation. The training head is discarded after adaptation. The saved representation is the last encoder CLS. A C0 run saves the unadapted backbone with the same pooling contract.

Choose simultaneous batch size and memory limits before comparing arms. A short CPU gradient check tests the loss implementation. Full-budget objective results require completed adaptation and evaluation on unchanged held-out subjects. For each experiment set PCL_JEPA to the corresponding absolute checkpoint directory to reuse the CLS extraction path. Record the input snapshot, adapted model content digest and arm name externally when using this override; the alias in the released-checkpoint E1 report is insufficient provenance for an adaptation study.

## Encoder version changes

Use `pcl.alignment.fit(new_anchors, original_anchors, method, penalty)` and apply the fitted map to incoming vectors before projecting into the original reader. Collect 10, 30, 100, 300 and 1,000 paired bootstrap anchors, preserving row identity. Record effective rank and fit each normalization only on those anchors. Ridge uses an identity prior in directions unconstrained by data. Orthogonal Procrustes chooses an SVD completion outside the observed span. Both choices influence low-anchor evaluation. Keep earlier vectors in their original coordinates, version new vectors, retain subject-level disjoint test sets, and compare unchanged, drifting, mapped and fully recomputed memories. Save the map and original reader for each run. Report held-out answer accuracy and total re-encoding cost alongside geometry. A rotation-recovery unit test verifies the fitting code.

The broader full-budget comparisons, exact-field supervision options and external benchmark audits are described in [the research protocol](../proposal/docs/00_research_protocol.md). The LeJEPA paper describes the objective family used here. [LeJEPA](https://arxiv.org/abs/2511.08544)

