"""Time a zero-training K=16 oracle against full evidence using static Qwen KV caches."""

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import torch
from transformers import StaticCache

from .reader import Reader, checkpoint_identity, write_json


class DecodeGraph:
    """Capture one greedy decode step and reuse its static KV buffers across requests."""

    @torch.inference_mode()
    def __init__(self, reader, prompt):
        self.reader, self.prompt = reader, prompt.contiguous()
        capacity = prompt.size(1) + 64
        self.cache = StaticCache(config=reader.decoder.config, max_cache_len=capacity)
        self.token = prompt[:, :1].clone()
        # Initialize cache addresses and kernels before capture.
        reader.decoder(
            input_ids=self.token, past_key_values=self.cache, use_cache=True, logits_to_keep=1
        )
        # CUDA graphs replay the original addresses of inputs allocated before
        # capture. Keep the position grid alive for the lifetime of the graph.
        self.positions = torch.arange(capacity, device=prompt.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            step = self.cache.get_seq_length().clone()
            allowed = (self.positions <= step)[None, None, None, :]
            logits = reader.decoder(
                input_ids=self.token,
                past_key_values=self.cache,
                attention_mask={"full_attention": allowed},
                position_ids=step.view(1, 1),
                use_cache=True,
                logits_to_keep=1,
            ).logits
            self.token.copy_(logits[:, -1].argmax(-1, keepdim=True))


@torch.inference_mode()
def verify_graph(reader):
    head = reader.tokenizer.encode(" Blue is the recorded color." * 40, add_special_tokens=False)[
        :128
    ]
    query = reader.tokenizer.encode(" What is the recorded color?", add_special_tokens=False)
    prompt = torch.tensor([head + query], device="cuda")
    engine = DecodeGraph(reader, torch.zeros((1, 1536), dtype=torch.long, device="cuda"))
    engine.cache.reset()
    logits = reader.decoder(
        input_ids=prompt, past_key_values=engine.cache, use_cache=True, logits_to_keep=1
    ).logits
    engine.token.copy_(logits[:, -1].argmax(-1, keepdim=True))
    ids = [engine.token.clone()]
    for _ in range(11):
        engine.graph.replay()
        ids.append(engine.token.clone())
    generated = torch.cat(ids, dim=1)[0].tolist()
    reference = reader.decoder.generate(
        input_ids=prompt, do_sample=False, max_new_tokens=12, pad_token_id=reader.pad
    )[0, prompt.size(1) :].tolist()
    if generated[: len(reference)] != reference:
        raise ValueError(f"Static graph and eager generation differ: {generated}, {reference}")
    return reference


@torch.inference_mode()
def trace(engine):
    reader, prompt, cache = engine.reader, engine.prompt, engine.cache
    torch.cuda.synchronize()
    start = time.perf_counter()
    cache.reset()
    token = (
        reader.decoder(input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)
        .logits[:, -1]
        .argmax(-1, keepdim=True)
    )
    engine.token.copy_(token)
    torch.cuda.synchronize()
    first = time.perf_counter() - start
    results = {}
    for generated in range(2, 65):
        engine.graph.replay()
        if generated in (4, 16, 64):
            torch.cuda.synchronize()
            total = time.perf_counter() - start
            results[generated] = [first, (total - first) / (generated - 1), total]
    return results


def run(out, repetitions):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    budget = 7.5 * 2**30
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(budget, free * 0.95) / total)
    reader = Reader("cuda")
    control = verify_graph(reader)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "free_start": free,
        "model": checkpoint_identity("qwen"),
        "decoder_sha256": reader.fingerprint(),
        "repetitions": repetitions,
        "backend": "SDPA, static KV, CUDA graph greedy decode",
        "graph_eager_parity_token_ids": control,
        "columns": ["ttft_s", "tpot_s", "e2e_s"],
        "cells": [],
    }
    out.mkdir(parents=True, exist_ok=True)
    for length in (512, 8192, 2048, 4096, 1024):
        for batch in (1, 4, 8):
            common = torch.randint(100, 16000, (batch, length + 48), device="cuda")
            traces = {"oracle": [], "text": []}
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            oom = False
            engines = {}
            try:
                for arm, n in (("oracle", 16), ("text", length)):
                    engines[arm] = DecodeGraph(reader, common[:, : n + 48])
                for i in range(repetitions + 1):
                    for arm in ("oracle", "text") if i % 2 else ("text", "oracle"):
                        times = trace(engines[arm])
                        if i:
                            traces[arm].append(times)
            except torch.OutOfMemoryError:
                oom = True
            for output in (4, 16, 64):
                cell = {"length": length, "batch": batch, "output": output}
                if not oom:
                    samples = {arm: [r[output] for r in group] for arm, group in traces.items()}
                    ratio = (
                        np.quantile(samples["oracle"], 0.95, axis=0)[2]
                        / np.quantile(samples["text"], 0.95, axis=0)[2]
                    )
                    cell.update(p95_ratio=float(ratio), samples=samples, passes=bool(ratio <= 0.55))
                else:
                    cell.update(passes=False, error="out_of_memory")
                cell["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                report["cells"].append(cell)
                write_json(out / "hardware.json", report)
                gc.collect()
            engines.clear()
    report["latency_pass"] = any(c["passes"] for c in report["cells"])
    write_json(out / "hardware.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repetitions", type=int, default=5)
    args = p.parse_args()
    run(args.out, args.repetitions)
