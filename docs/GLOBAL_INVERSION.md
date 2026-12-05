# Exhaustive four-digit recovery from pooled latent vectors

This diagnostic uses the fixed synthetic data from the [frozen stream](FROZEN_STREAM.md). It asks whether cosine comparison with re-encoded hypotheses recovers a known-format string from a stored global vector. The question supplies the unit identifier and the field. The reader also knows the write-time sentence template and that the answer has four decimal digits. The procedure exhausts `0000` through `9999`, including leading zeros. It fixes a prediction before looking up the answer or its rank.

The evaluation selects twelve subjects from the 200 answerable access-code questions in the stream. It takes two subjects with leading-zero value-first writes, two with other value-first writes, four with multiple eligible written versions, and four other canonical subjects. Each stratum breaks ties by subject ID, with priority for leading zeros in the two canonical strata. The scorer records the selected subject and query IDs before encoding. The two canonical arms use all answerable queries for those twelve subjects. The MPNet arm reads the original bfloat16 SQLite payloads. The canonical JEPA arm re-encodes the same original evidence sentences with released JEPA and saves the vectors in a separate bfloat16 SQLite store. The third arm uses original post-switch value-first payloads of the selected subjects. Each arm uses its write-time encoder and rendering for the candidate bank.

The matcher pools candidate vectors in float32, rounds them to bfloat16 at the original storage precision and computes cosine in float32. If scores tie exactly it chooses the lexicographically first zero-padded code. The result archive records the runner-up, margin, number of top-score ties, byte collisions in each bank and the gold rank. To measure repeatability, the scorer encodes each original statement both alone and in a group and compares the resulting bfloat16 vectors element by element with the stored payload. A separate two-record fixture uses the same opaque subject for 0739 and 0793.

Qwen uses the original frozen E2 projector for the encoder in each arm. The diagnostic times this baseline using the stored vectors and the original question text. It compares the repeated MPNet completions and generated token sequences with the archived stream generations. The value-first arm also records the original stream's MPNet-projector outputs for its unaligned and affine-aligned reads.

For timing, the exhaustive diagnostic shares a bank across queries for the same subject and write template. Its reported physical work counts each bank once. The online-equivalent cost counts a fresh bank for each individual read and estimates the resulting time from the corresponding measured bank duration. The reported exact-answer oracle knows the format and the rendering, and its compute cost grows with the number of possible strings.

## Bounded results

The canonical arms cover the same 20 reads of 19 written versions. Eight reads use codes starting with zero. The four original value-first reads cover four written versions and include two with a leading zero.

| Stored vector | Exhaustive exact | Frozen Qwen exact | Archived target with a byte-identical candidate | Median top-two cosine gap |
|---|---:|---:|---:|---:|
| Original MPNet, canonical | 20/20 | 0/20 | 20/20 | 0.000646 |
| Recomputed JEPA, canonical | 20/20 | 0/20 | 10/20 | 0.000116 |
| Original JEPA, value first | 4/4 | 0/4 | 4/4 | 0.000068 |

All 30 banks, including the two fixture banks, contained 10,000 byte-distinct bfloat16 candidates. There were no top-score ties. Each canonical encoder ranked both 0739 and 0793 first in its neutral fixture. Their top-two cosine gaps were 0.001158 and 0.000362 for MPNet, and 0.000310 and 0.000055 for JEPA. Direct Qwen returned `5555` for both MPNet fixture vectors and `1000` for both JEPA fixture vectors.

Encoding each statement alone and in a group produced identical bfloat16 values on 12/19 MPNet, 12/19 canonical JEPA and 3/4 value-first JEPA versions. The grouped encodings matched the stored payload element by element for 9/19, 19/19 and 2/4, respectively. All selected reads still ranked the correct code first with the exhaustive matcher.

| Stored vector | Timed bank hypotheses | Shared bank time | Median measured single-read bank | Estimated fresh bank per read, total | Batched Qwen total |
|---|---:|---:|---:|---:|---:|
| Original MPNet, canonical | 120,000 | 96.48 s | 9.12 s | 156.24 s | 4.40 s |
| Recomputed JEPA, canonical | 120,000 | 135.16 s | 11.70 s | 222.08 s | 2.62 s |
| Original JEPA, value first | 40,000 | 49.95 s | 12.50 s | 49.95 s | 2.74 s |

Timings use one RTX 5070 Ti Laptop GPU. Each bank performs 40 batched encoder forwards with a maximum batch of 256. The single-read column uses banks queried once. The table excludes the two fixture banks, which add 20,000 hypotheses. The Qwen column times one stream batch per arm with a maximum batch of 32 after loading weights. Rerunning MPNet through Qwen reproduced 18/20 of the archived completion strings and 5/20 of the raw token arrays. Both sets of MPNet generations scored zero exact codes.

The diagnostic establishes exact recovery in this cohort with the model, writer template, subject and full four-digit candidate format supplied. Transfer to unfamiliar templates or missing inputs requires a separate evaluation. [Cohort](../results/global_inversion/cohort.json) · [Raw results and costs](../results/global_inversion/report.json)

## Reproduce

Recreate the frozen stream SQLite store at `runs/frozen-stream-88022/memory.sqlite` with the published snapshots and use the local checkpoint cache.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -m pcl.global_inversion
```

The scorer checks the archived synthetic corpus and original payload digests before running. It keeps resumable score banks in `runs/global-inversion/banks`. The report, per-question records and per-bank costs go in `results/global_inversion`.
