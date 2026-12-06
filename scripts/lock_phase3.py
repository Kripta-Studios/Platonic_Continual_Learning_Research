"""Freeze the Phase 3 protocol before inference and independently verify it at close."""

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pcl.models import checkpoint
from pcl.provenance import identify


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(data)
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save(path, obj):
    atomic(path, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode())


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def snapshot(root):
    docs = sorted([root / "docs/CONSEJO_FASE3_ES.md", *root.glob("docs/FASE3_*.md")])
    amendments = {"FASE3_ENMIENDA_DIAG_JEPA.md", "FASE3_ENMIENDA_SYS0_TERMAL.md"}
    if len(docs) != 8 or not amendments.issubset(p.name for p in docs):
        raise ValueError("Expected the six Phase 3 protocol documents and both amendments")
    sources = [p for d in ("pcl", "scripts", "tests") for p in (root / d).glob("*.py")]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for path in sorted([*docs, *sources, root / "requirements-study.txt"]):
            entry = zipfile.ZipInfo(path.relative_to(root).as_posix(), (1980, 1, 1, 0, 0, 0))
            archive.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    protocol_inputs = {p.relative_to(root).as_posix(): sha(p) for p in docs + sources}
    protocol = hashlib.sha256(json.dumps(protocol_inputs, sort_keys=True).encode()).hexdigest()
    return buf.getvalue(), protocol


def check_history(root):
    ledger = root / "results/SHA256SUMS"
    history = [line for line in ledger.read_text().splitlines() if "  results/phase3/" not in line]
    # The historical ledger itself is pinned so deleting/replacing entries cannot pass.
    pinned = subprocess.check_output(["git", "show", "c85d1f7:results/SHA256SUMS"], cwd=root)
    if history != pinned.decode().splitlines() or len(history) != 228:
        raise ValueError("Changed historical ledger")
    for line in history:
        expected, name = line.split("  ", 1)
        if sha(root / name) != expected:
            raise ValueError(f"Historical artifact changed: {name}")
    return history


def lock(folder, *, finalize=False, exploratory=False, root=ROOT):
    from pcl.migration_data import PHASE3_CORPORA

    if set(PHASE3_CORPORA) != {"paws", "factual"}:
        raise ValueError("Unexpected confirmatory Track A source")
    folder = folder.resolve()
    dirty = git(
        root,
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        "pcl",
        "tests",
        "scripts",
        "docs",
        "requirements-study.txt",
    )
    if dirty and not exploratory:
        raise ValueError(f"Dirty source tree:\n{dirty}")
    if exploratory:
        if finalize:
            raise ValueError("Exploratory results cannot enter the public ledger")
        folder = root / "results/exploratory/phase3"
    blob, protocol = snapshot(root)
    state = {
        "pre_run_commit": git(root, "rev-parse", "HEAD"),
        "pre_run_source_sha256": hashlib.sha256(blob).hexdigest(),
        "protocol_sha256": protocol,
        "exploratory": exploratory,
    }
    statefile = folder / "lock_state.json"
    archive = folder / "pre_run_source.zip"
    if statefile.exists() and json.loads(statefile.read_bytes()) != state:
        raise ValueError("Existing pre-run lock differs from current source")
    if archive.exists() and sha(archive) != state["pre_run_source_sha256"]:
        raise ValueError("Pre-run archive differs from current source")
    if not finalize:
        atomic(archive, blob)
        if sha(archive) != state["pre_run_source_sha256"]:
            raise ValueError("Written source archive failed SHA-256 verification")
        save(statefile, state)
        return state
    if folder != (root / "results/phase3").resolve() or not (
        archive.is_file() and statefile.is_file()
    ):
        raise ValueError("Finalization requires a prior public Phase 3 lock")
    history = check_history(root)
    from scripts.verify_phase3 import verify

    report = verify(folder)
    report.update(
        state,
        post_run_source_sha256=hashlib.sha256(blob).hexdigest(),
        versions={
            p: importlib.metadata.version(p)
            for p in ("torch", "transformers", "numpy", "pyarrow", "scikit-learn", "scipy")
        },
        checkpoints={key: identify(checkpoint(key)) for key in report["used_checkpoints"]},
    )
    atomic(folder / "source.zip", blob)
    save(folder / "audit.json", report)
    ledger = root / "results/SHA256SUMS"
    lines = history + [
        f"{sha(p)}  {p.relative_to(root).as_posix()}"
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    ]
    sep = "\r\n" if b"\r\n" in ledger.read_bytes() else "\n"
    atomic(ledger, (sep.join(lines) + sep).encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pre-run", action="store_true")
    mode.add_argument("--finalize", action="store_true")
    parser.add_argument(
        "--out", "--folder", dest="folder", type=Path, default=ROOT / "results/phase3"
    )
    parser.add_argument("--exploratory", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            lock(args.folder, finalize=args.finalize, exploratory=args.exploratory), indent=2
        )
    )
