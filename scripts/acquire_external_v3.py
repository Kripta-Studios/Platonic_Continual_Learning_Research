"""Acquire the revision-pinned FactConsolidation split during authorized Stage 3.3A."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.lock_phase3 import save, sha


def prerequisites(folder):
    from pcl.stream_v3 import verify_temporal
    from scripts.verify_phase3 import require_stage_zero

    folder = require_stage_zero(folder)
    gates = verify_temporal(folder)
    if not (gates["G-TEMP-v3"] and gates["G-EXTRACT-v3"]):
        raise ValueError("Temporal and extraction gates must both pass")


def acquire(out, revision=None):
    if os.environ.get("HF_HUB_OFFLINE") != "0":
        raise ValueError("External acquisition requires an explicit Stage 3.3A online session")
    try:
        prerequisites(out.parent)
        if out.exists():
            raise FileExistsError(out)
        from huggingface_hub import HfApi, hf_hub_download
        import pyarrow.parquet as pq

        repo = "ai-hyz/MemoryAgentBench"
        info = HfApi().dataset_info(repo, revision=revision)
        if (
            not re.fullmatch(r"[a-f0-9]{40}", info.sha)
            or not info.card_data
            or not info.card_data.get("license")
        ):
            raise ValueError("Missing immutable revision or license")
        files = sorted(
            f.rfilename
            for f in info.siblings
            if "factconsolidation" in re.sub("[^a-z]", "", f.rfilename.casefold())
            and f.rfilename.endswith(".parquet")
        )
        if not files:
            raise ValueError("No FactConsolidation parquet files in pinned revision")
        artifacts = []
        ids = set()
        for filename in files:
            local = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=info.sha))
            rows = pq.read_table(local).to_pylist()
            questions = 0
            for row in rows:
                context_hash = hashlib.sha256(row["context"].encode()).hexdigest()
                for question in row["questions"]:
                    key = (context_hash, question)
                    if key in ids:
                        raise ValueError("Duplicate FactConsolidation item")
                    ids.add(key)
                    questions += 1
            artifacts.append(
                {
                    "filename": filename,
                    "local_path": str(local),
                    "sha256": sha(local),
                    "contexts": len(rows),
                    "items": questions,
                }
            )
        if len(ids) < 256:
            raise ValueError("Insufficient independent evaluation items")
        save(
            out,
            {
                "repo": repo,
                "revision": info.sha,
                "license": info.card_data["license"],
                "dataset": "memoryagentbench_factconsolidation",
                "files": artifacts,
                "items": len(ids),
            },
        )
    finally:
        os.environ["HF_HUB_OFFLINE"] = "1"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["memoryagentbench_factconsolidation"], required=True)
    p.add_argument("--revision")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    acquire(args.out, args.revision)
