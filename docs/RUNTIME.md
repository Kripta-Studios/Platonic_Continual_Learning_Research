# Running the local pilot

Use PowerShell from the project root. The commands below target the local pilot. The budgets in [the original runbook](../proposal/docs/05_hardware_and_runbook.md) describe the larger study. Record the actual encoder, decoder, sample counts, optimizer steps and seeds with every result.

```powershell
$py = (Resolve-Path '..\marine-echo-jepa\.venv\Scripts\python.exe').Path
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
& $py -c "import torch, transformers; print(torch.__version__, torch.version.cuda, transformers.__version__, torch.cuda.get_device_name(), torch.cuda.is_bf16_supported(), torch.cuda.mem_get_info())"
& $py -m pcl.reader --stage p0 --out runs/p0
& $py -m pcl.e1 --out runs/e1
& $py -m pcl.reader --stage p0 --conditioning center-rms --out runs/p0-calibrated
& $py -m pcl.reader --stage e2 --p0 runs/p0-calibrated --out runs/e2
```

Run each stage separately and inspect its artifacts before proceeding. Check the stage CLI help for the run configuration and output paths. The downstream stream entry point is `python -m pcl.stream`. Stream results require a frozen reader, a recorded split, and a passing oracle-evidence transfer check for the representation being tested.

## Local inventory on 5 December 2026

The marine-echo interpreter reported Python 3.12.13, Torch 2.11.0+cu128, CUDA runtime 12.8, Transformers 5.17.0, tokenizers 0.23.2, safetensors 0.8.0, NumPy 2.5.3 and psutil 7.2.2. Torch could see the NVIDIA GeForce RTX 5070 Ti Laptop GPU. Driver 591.86 reported 12,227 MiB total and 9,432 MiB free at inspection. Available memory varies with display and other processes. The interpreter lacks sentence-transformers, peft and stable-pretraining. Standard Hugging Face model/tokenizer loading and an explicitly implemented pooling rule are sufficient for an ordinary embedding baseline. Use the released encoder's own extraction rule for the JEPA arm.

| Cached model | Snapshot | Width | Verification |
|---|---|---:|---|
| Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` | 1,024 | Config, tokenizer and safetensors header |
| Qwen/Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | 2,048 | Config, tokenizer and both weight shard headers |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` | 384 | Config, tokenizer and weight header |
| sentence-transformers/all-mpnet-base-v2 | `e8c3b32edf5434bc2275fc9bab85f82640a19130` | 768 | Config, tokenizer and weight header |
| galilai-group/platonic-captioner-photo | `c93499dfd07fc19c03469074216d9ae26f409f39` | 768 per proposal | Located text_jepa model, mean, config and tokenizer files |

These inventory checks ran without downloading weights or launching training. Use the pinned snapshot directories beneath `$env:USERPROFILE\.cache\huggingface\hub` and load with `local_files_only=True`. A full comparison of learning objectives additionally requires identical starting weights, complete training views and a pinned implementation of each loss. The inspected cache had no snapshot under the canonical google-bert/bert-base-uncased repository name. Comparing available pretrained encoders supports a checkpoint comparison only.

## Reader and profiling checks

1. Cache the frozen encoder outputs and unload it before moving the decoder to CUDA. Record pooling, centering, normalization, dtype, token limits, the fact ID order and split hash. Test a padding-invariant example. Reject any truncated fact whose decisive field was removed.
2. Derive hidden sizes from the loaded configs. The proposal projects one vector through a GELU MLP to eight decoder embeddings per fact. Insert these at the declared evidence position, include them in the attention mask and ignore their training labels. Tokenize the answer in its actual chat context, verify the first supervised next-token target, and check that padding and prompt tokens have label -100. Greedy evaluation uses the same answer parser across arms and disables Qwen thinking.
3. Keep the decoder in evaluation mode with parameters frozen. Keep autograd enabled during the reader's training forward pass and disable KV caching for that pass. Overfit the diagnostic facts, measure the reader gradient norm, inspect decoder gradients and compare decoder weight hashes. Verify the reloaded reader on the same examples in a new process. Report training loss and exact generation separately.
4. E1 measures whether complete facts remain distinguishable from hard near-misses, including a changed digit or swapped role. For E2, pair the questions and oracle records across text, correct latent, shuffled latent and no-evidence arms. Save each generated answer, canonical truth, evidence IDs and truncation flag. Use disjoint entities/worlds for evaluation. A successful P0 overfit alone supplies no transfer evidence.
5. For the larger timing study, warm up, reset peak CUDA counters, synchronize around measured steps and record 100 representative microbatches. Measure optimizer updates separately from microbatches, plus warm and cold end-to-end queries, output lengths, host RSS, and peak allocated/reserved GPU bytes. A smaller pilot must report its actual measurement count. On OOM record the failed configuration and restart from a clean process. The proposal permits true encoder batch 32 across matched arms in place of 64. Accumulation changes the batch statistics of SIGReg.

For replication retain the exact command, code revision or source hashes, dependency versions, immutable model revisions, generator and optimizer seeds, split checksums, exposure counts, checkpoint hashes and unaggregated predictions. The proposed screening seed is 7 and the proposed finalist seeds are 7, 17, 29, 43 and 71. Use separate seed namespaces for bootstrap, validation and final worlds.

The neighboring Infraestructure_Projects/.venv also reported Python 3.12.13, Torch 2.11.0+cu128, CUDA availability, Transformers 5.24.0 and sentence-transformers 6.3.0. Its stable_pretraining import was unavailable. Record which interpreter ran each arm because the Transformers versions differ.
