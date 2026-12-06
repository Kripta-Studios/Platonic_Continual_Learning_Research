"""Verify the frozen decoder backward memory floor at measured break-even operating points."""

import argparse
import gc
import json
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint as recompute

from .reader import Reader, write_json


def sparse_loss(reader, hidden, target, chunk_size=16):
    states = hidden.reshape(-1, hidden.size(-1))
    labels = target.reshape(-1)

    def loss(block, truth):
        return torch.nn.functional.cross_entropy(
            reader.decoder.lm_head(block).float(), truth, reduction="sum"
        )

    total = sum(
        recompute(loss, states[i : i + chunk_size], labels[i : i + chunk_size], use_reentrant=False)
        for i in range(0, len(states), chunk_size)
    )
    return total / len(states)


def run(folder):
    curve = json.loads((folder / "hardware.json").read_bytes())
    if "latency_pass" not in curve or len(curve["cells"]) != 45:
        raise ValueError("Incomplete hardware latency grid")
    eligible = sorted((c for c in curve["cells"] if c["passes"]), key=lambda c: c["p95_ratio"])
    report = {"pass": False, "config": None, "memory_probes": []}
    if eligible:
        cap = int(7.5 * 2**30)
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(cap, free * 0.95) / total)
        reader = Reader("cuda")
        # Checkpointing in Transformers is activated by training mode. Qwen's
        # attention dropout is zero; decoder parameters remain frozen.
        assert reader.decoder.config.attention_dropout == 0
        reader.decoder.gradient_checkpointing_enable({"use_reentrant": False})
        reader.decoder.train()
        for cell in eligible:
            b, t = cell["batch"], cell["output"]
            torch.cuda.reset_peak_memory_stats()
            try:
                # Include BF16 contextual states and Q-CAM attention workspace.
                states = torch.randn(b, cell["length"], 128, device="cuda", dtype=reader.dtype)
                queries = torch.randn(
                    b, 16, 128, device="cuda", dtype=reader.dtype, requires_grad=True
                )
                projection = torch.nn.Linear(
                    128, reader.embeddings.embedding_dim, device="cuda", dtype=reader.dtype
                )
                slots = projection(
                    torch.nn.functional.scaled_dot_product_attention(queries, states, states)
                )
                ids = torch.ones(b, 48 + t, dtype=torch.long, device="cuda")
                inputs = torch.cat((slots, reader.embeddings(ids)), dim=1)
                hidden = reader.decoder.model(
                    inputs_embeds=inputs, use_cache=False
                ).last_hidden_state
                sparse_loss(reader, hidden[:, -t - 1 : -1], ids[:, -t:]).backward()
                peak = torch.cuda.max_memory_reserved()
                report["memory_probes"].append({"batch": b, "output": t, "peak_reserved": peak})
                if peak <= cap:
                    report.update(
                        {
                            "pass": True,
                            "config": {
                                k: cell[k] for k in ("batch", "output", "length", "p95_ratio")
                            },
                        }
                    )
                    break
            except torch.OutOfMemoryError:
                report["memory_probes"].append({"batch": b, "output": t, "error": "out_of_memory"})
            gc.collect()
            torch.cuda.empty_cache()
    write_json(folder / "hardware-gate.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    run(p.parse_args().folder)
