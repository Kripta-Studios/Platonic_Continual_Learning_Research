"""Time a zero-training K=16 oracle against full evidence using static Qwen KV caches."""

import argparse
import gc
import hashlib
import json
import random
import subprocess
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
            input_ids=self.token,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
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
    head = reader.tokenizer.encode(
        " Blue is the recorded color." * 40, add_special_tokens=False
    )[:128]
    query = reader.tokenizer.encode(
        " What is the recorded color?", add_special_tokens=False
    )
    prompt = torch.tensor([head + query], device=reader.device)
    engine = DecodeGraph(
        reader, torch.zeros((1, 1536), dtype=torch.long, device=reader.device)
    )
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
        input_ids=prompt,
        do_sample=False,
        eos_token_id=[],
        max_new_tokens=12,
        pad_token_id=reader.pad,
    )[0, prompt.size(1) :].tolist()
    if len(reference) != 12 or generated != reference:
        raise ValueError(
            f"Static graph and eager generation differ: {generated}, {reference}"
        )
    return reference


@torch.inference_mode()
def trace(engine, last=64):
    reader, prompt, cache = engine.reader, engine.prompt, engine.cache
    torch.cuda.synchronize()
    start = time.perf_counter()
    cache.reset()
    token = (
        reader.decoder(
            input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        .logits[:, -1]
        .argmax(-1, keepdim=True)
    )
    engine.token.copy_(token)
    torch.cuda.synchronize()
    first = time.perf_counter() - start
    results = {}
    for generated in range(2, last + 1):
        engine.graph.replay()
        if generated in (4, 16, 64):
            torch.cuda.synchronize()
            total = time.perf_counter() - start
            results[generated] = [first, (total - first) / (generated - 1), total]
    return results


CELLS = (
    (1, 300, 4),
    (1, 300, 16),
    (1, 1024, 16),
    (1, 2048, 4),
    (1, 2048, 16),
    (4, 2048, 4),
)


class StageBudget:
    """Project elapsed wall time once at least a tenth of registered work is observed."""

    def __init__(self, stage, hours, units, clock=time.monotonic):
        self.stage, self.limit, self.units = stage, hours * 3600, units
        self.clock, self.started, self.done = clock, clock(), 0

    def advance(self, units=1):
        self.done += units
        elapsed = self.clock() - self.started
        fraction = min(self.done / self.units, 1)
        if fraction >= 0.1 and elapsed / fraction > 1.25 * self.limit:
            path = Path("results/exploratory/phase3") / f"{self.stage}-budget-stop.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(
                path,
                dict(
                    stage=self.stage,
                    elapsed_s=elapsed,
                    fraction=fraction,
                    projected_s=elapsed / fraction,
                    budget_s=self.limit,
                ),
            )
            raise RuntimeError(f"{self.stage} projects over 125% of its time budget")


def single_cache_trial(build, measure, order, release):
    result = {}
    for arm in order:
        engine = build(arm)
        try:
            result[arm] = measure(engine)
        finally:
            del engine
            release()
    return result


def release_cache():
    gc.collect()
    torch.cuda.empty_cache()


def summarize(samples):
    x = np.asarray(samples, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or len(x) < 30
        or not np.isfinite(x).all()
        or (x <= 0).any()
    ):
        raise ValueError("Expected 30 or more positive finite TTFT/TPOT/E2E traces")
    rng = np.random.default_rng(7)
    resamples = x[rng.integers(len(x), size=(2000, len(x))), 2]
    drift = float(np.median(x[20:30, 2]) / np.median(x[:10, 2]))
    return dict(
        median=np.median(x, axis=0).tolist(),
        p95=np.quantile(x, 0.95, axis=0).tolist(),
        e2e_p95_ci95=np.quantile(
            np.quantile(resamples, 0.95, axis=1), [0.025, 0.975]
        ).tolist(),
        e2e_median_ci95=np.quantile(
            np.median(resamples, axis=1), [0.025, 0.975]
        ).tolist(),
        thermal_ratio=drift,
        thermal_parity_pass=drift <= 1.15,
    )


def run_trials(
    build,
    measure,
    release,
    telemetry,
    repetitions,
    seed,
    budget=None,
):
    if repetitions < 30:
        raise ValueError("G-SYS-0 requires at least 30 timed trials")
    first, middle = random.Random(seed).sample(["oracle", "text"], 2)
    split = repetitions // 2
    trials = [dict(order=[], samples={}) for _ in range(repetitions)]
    blocks = []
    for arm, start, stop in ((first, 0, split), (middle, 0, repetitions),
                             (first, split, repetitions)):
        engine = build(arm)
        try:
            for _ in range(5):
                measure(engine)
            for row in trials[start:stop]:
                row["samples"][arm] = measure(engine)
                row["order"].append(arm)
            blocks.append(dict(arm=arm, trial_start=start, trial_stop=stop, **telemetry()))
            if budget is not None:
                budget.advance((stop - start) / 2)
        finally:
            del engine
            release()
    stats = {arm: summarize([r["samples"][arm] for r in trials]) for arm in (first, middle)}
    drift = max(s["thermal_ratio"] for s in stats.values())
    ratio = stats["oracle"]["p95"][2] / stats["text"]["p95"][2]
    return dict(
        trials=trials,
        blocks=blocks,
        stats=stats,
        cooldown=drift > 1.10,
        p95_ratio=ratio,
        thermal_parity_pass=drift <= 1.15,
        passes=drift <= 1.15 and ratio <= 0.55,
    )


def telemetry():
    data = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=temperature.gpu,power.draw,clocks.current.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .split(",")
    )
    temperature, watts, mhz = map(float, data)
    return dict(
        temperature_c=temperature,
        watts=watts,
        clock_mhz=mhz,
        free_bytes=torch.cuda.mem_get_info()[0],
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )


def retrieval_cost(repetitions):
    from .models import Encoder
    from .stream_v2 import world, ask_text

    (bank_path,) = Path("runs/phase2-migration").glob("mpnet-*.pt")
    bank = torch.load(bank_path, map_location="cpu", weights_only=True)[:10000]
    if len(bank) != 10000:
        raise ValueError("Latency reference requires a 10k-document bank")
    bank = torch.nn.functional.normalize(bank)
    report = {}
    for device in ("cpu", "cuda"):
        encoder = Encoder("mpnet", device=device)
        times = []
        for i in range(5 + repetitions):
            question = ask_text(world(i % 256)[2][1])
            start = time.perf_counter()
            vector = encoder.encode([question])[0]
            encoded = time.perf_counter()
            (bank @ vector).topk(10)
            done = time.perf_counter()
            if i >= 5:
                times.append([encoded - start, done - encoded])
        report[device] = {
            "columns": ["encode_s", "search_s"],
            "samples": times,
            "documents": len(bank),
        }
        del encoder
        release_cache()
    return report


def require_engineering_gate(folder):
    from scripts.lock_phase3 import ROOT, sha, snapshot
    from scripts.verify_phase3 import verify_diag

    state = json.loads((folder / "lock_state.json").read_bytes())
    source, protocol = snapshot(ROOT)
    if (
        state["exploratory"]
        or protocol != state["protocol_sha256"]
        or hashlib.sha256(source).hexdigest() != state["pre_run_source_sha256"]
        or sha(folder / "pre_run_source.zip") != state["pre_run_source_sha256"]
    ):
        raise ValueError(
            "Confirmatory pre-run source lock differs from the current tree"
        )
    if not verify_diag(folder)["data_pass"]:
        raise ValueError("G-DIAG-DATA failed; GPU stages are closed")


def run_phase3(out, repetitions):
    from .hardware import vram_cap
    from .reader_gate import MODELS

    if repetitions < 30:
        raise ValueError("G-SYS-0 requires at least 30 timed trials")
    require_engineering_gate(out.parent)
    budget = StageBudget("sys0", 0.35, 2 * len(CELLS) * repetitions)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "models": {},
        "retrieval": retrieval_cost(repetitions),
        "pass": False,
        "columns": ["ttft_s", "tpot_s", "e2e_s"],
    }
    cooldown_pending = False
    for name in MODELS.values():
        cap = vram_cap(name)
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(cap, free * 0.95) / total)
        reader = Reader("cuda", name)
        cells = []
        report["models"][name] = dict(
            graph_eager_parity_token_ids=verify_graph(reader),
            decoder_sha256=reader.fingerprint(),
            cells=cells,
        )
        release_cache()
        for idx, (batch, length, output) in enumerate(CELLS):
            if cooldown_pending:
                time.sleep(30)
            common = torch.randint(100, 16000, (batch, length + 48), device="cuda")

            def build(arm):
                return DecodeGraph(
                    reader, common[:, :64] if arm == "oracle" else common
                )

            torch.cuda.reset_peak_memory_stats()
            cell = dict(batch=batch, length=length, output=output)
            try:

                cell.update(
                    run_trials(
                        build,
                        lambda e: trace(e, output)[output],
                        release_cache,
                        telemetry,
                        repetitions,
                        7 + idx,
                        budget=budget,
                    )
                )
            except torch.OutOfMemoryError:
                cell.update(error="out_of_memory", passes=False)
            cell["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            cell["passes"] &= cell["peak_reserved_bytes"] <= cap
            cells.append(cell)
            cooldown_pending = cell.get("cooldown", False)
            write_json(out, report)
            common = None
            release_cache()
        report["models"][name]["ghw_pass"] = any(c["passes"] for c in cells)
        reader = None
        release_cache()
    report["pass"] = all(
        all(
            c.get("thermal_parity_pass", False)
            and c["peak_reserved_bytes"] <= vram_cap(name)
            for c in model["cells"]
        )
        for name, model in report["models"].items()
    )
    write_json(out, report)


def run(out, repetitions):
    """Legacy Phase 2 grid with isolated caches."""
    torch.set_num_threads(1)
    torch.manual_seed(7)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(7.5 * 2**30, free * 0.95) / total)
    reader = Reader("cuda")
    report = dict(
        gpu=torch.cuda.get_device_name(),
        free_start=free,
        model=checkpoint_identity("qwen"),
        decoder_sha256=reader.fingerprint(),
        repetitions=repetitions,
        graph_eager_parity_token_ids=verify_graph(reader),
        backend="SDPA, single static KV, CUDA graph greedy decode",
        columns=["ttft_s", "tpot_s", "e2e_s"],
        cells=[],
    )
    out.mkdir(parents=True, exist_ok=True)
    for length in (512, 8192, 2048, 4096, 1024):
        for batch in (1, 4, 8):
            common = torch.randint(100, 16000, (batch, length + 48), device="cuda")

            def build(arm):
                return DecodeGraph(
                    reader, common[:, :64] if arm == "oracle" else common
                )

            trials = []
            torch.cuda.reset_peak_memory_stats()
            try:
                for i in range(repetitions + 1):
                    sample = single_cache_trial(
                        build,
                        trace,
                        ("oracle", "text") if i % 2 else ("text", "oracle"),
                        release_cache,
                    )
                    if i:
                        trials.append(sample)
            except torch.OutOfMemoryError:
                trials.clear()
            for output in (4, 16, 64):
                cell = dict(
                    length=length,
                    batch=batch,
                    output=output,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
                if trials:
                    samples = {
                        arm: [trial[arm][output] for trial in trials]
                        for arm in ("oracle", "text")
                    }
                    ratio = (
                        np.quantile(samples["oracle"], 0.95, axis=0)[2]
                        / np.quantile(samples["text"], 0.95, axis=0)[2]
                    )
                    cell.update(
                        samples=samples,
                        p95_ratio=float(ratio),
                        passes=bool(ratio <= 0.55),
                    )
                else:
                    cell.update(error="out_of_memory", passes=False)
                report["cells"].append(cell)
            write_json(out / "hardware.json", report)
    report["latency_pass"] = any(c["passes"] for c in report["cells"])
    write_json(out / "hardware.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repetitions", type=int)
    p.add_argument("--phase3-6cells", "--cells-phase3", action="store_true")
    p.add_argument("--single-cache", action="store_true")
    p.add_argument("--thermal-cooldown", type=int, choices=[30], default=30)
    p.add_argument("--thermal-parity", type=float, choices=[1.15], default=1.15)
    p.add_argument("--models", choices=["qwen3-0.6b,qwen3-1.7b"])
    args = p.parse_args()
    if args.phase3_6cells:
        run_phase3(args.out, args.repetitions if args.repetitions is not None else 30)
    else:
        run(args.out, args.repetitions if args.repetitions is not None else 5)
