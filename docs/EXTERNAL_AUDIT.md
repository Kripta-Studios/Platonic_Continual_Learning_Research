# OAKS-BABI chronology audit

Use the OAKS-BABI 128k/2k release, revision `0bbc4b3877eae5f9335f07c5e485aabf1d9136e9`. Preserve its twelve complete streams and integer chunk order. The JSON contains source chunks, curated fact sentences and per-question per-chunk answer lists. It does not supply a minimal supporting record set for every answer. A per-question oracle-retrieval score like E2's would require additional support annotations. The restricted-vocabulary bootstrap reader also lacks training on these question and answer formats. [Dataset source and license](https://github.com/adobe-research/OAKS/tree/0bbc4b3877eae5f9335f07c5e485aabf1d9136e9)

Before external neural evaluation, measure a temporal scoring diagnostic: given the annotated answer list at the preceding chunk, how often does copying that list answer the next chunk correctly? Count only adjacent pairs with annotations at both chunks. Compare unordered multisets of typed JSON answer values and report exact ordered-list equality separately. Exclude first observations from the denominator. This diagnostic receives previous gold values. It measures the prevalence of unchanged targets. It is not the official benchmark score, an inference baseline with realistic evidence, or an external result for the trained reader. Report counts per stream and question type plus a macro average over streams. Commit only aggregate counts and input digests.

```powershell
& $py -m pcl.external_audit --input runs/external/oaks-b.json --out runs/external/audit.json
```

For external reader validation, partition by entire stream, freeze evidence parsing and answer-list scoring, and compare actual retrieval with raw text on the same queries. Open issues include chronology-aware sentence extraction, handling multi-item answers and calibrating abstention. The separate MemoryAgentBench FactConsolidation design is in the supplied proposal.

