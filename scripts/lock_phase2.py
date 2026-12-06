"""Archive local Phase 2 sources and extend the public result ledger after verification."""

import hashlib
import importlib.metadata
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from verify_phase2 import verify

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/phase2"


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    ledger = ROOT / "results/SHA256SUMS"
    prior = ledger.read_text(encoding="utf-8").splitlines()
    historical = [line for line in prior if "  results/phase2/" not in line]
    for line in historical:
        expected, relative = line.split("  ", 1)
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Historical artifact changed: {relative}")
    report = verify(FOLDER)
    if "hardware_latency_pass" not in report:
        raise ValueError("Incomplete hardware grid")
    hardware = json.loads((FOLDER / "hardware-gate.json").read_bytes())
    binding = None
    if hardware["pass"]:
        binding = json.loads((FOLDER / "binding-gate.json").read_bytes())
        report["local_adapter_checkpoints"] = {
            f"runs/phase2-qcam/binding-{seed}.pt": sha(ROOT / f"runs/phase2-qcam/binding-{seed}.pt")
            for seed in binding["seeds"]
        }
    if not hardware["pass"] or binding is None or not binding["pass"]:
        report["kv_gate"] = json.loads((FOLDER / "kv.json").read_bytes())["gate"]
    else:
        report["g1_gate"] = json.loads((FOLDER / "longstream-gate.json").read_bytes())["pass"]
    for name in ("migration-whitened.json", "migration-legacy.json", "unpaired.json"):
        if not (FOLDER / name).is_file():
            raise ValueError("Missing migration control: " + name)
    paths = sorted(
        [
            *ROOT.glob("pcl/*.py"),
            *ROOT.glob("tests/*.py"),
            *ROOT.glob("scripts/*.py"),
            ROOT / "requirements-study.txt",
            ROOT / "docs/PHASE2_RESEARCH_COUNCIL.md",
            ROOT / "docs/PHASE2_BINDING_PROTOCOL.md",
            ROOT / "docs/PHASE2_EXECUTION_ES.md",
        ]
    )
    with zipfile.ZipFile(FOLDER / "source.zip", "w") as archive:
        for path in paths:
            info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix(), (1980, 1, 1, 0, 0, 0))
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    report.update(
        base_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        python=sys.version,
        versions={
            k: importlib.metadata.version(k)
            for k in ("torch", "transformers", "numpy", "pyarrow", "scikit-learn", "scipy")
        },
        source_sha256=sha(FOLDER / "source.zip"),
    )
    (FOLDER / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = historical + [
        sha(p) + "  " + p.relative_to(ROOT).as_posix()
        for p in sorted(FOLDER.iterdir())
        if p.is_file()
    ]
    # Preserve the ledger's original on-disk newline convention.
    sep = "\r\n" if b"\r\n" in ledger.read_bytes() else "\n"
    temporary = ledger.with_suffix(".phase2.tmp")
    temporary.write_bytes((sep.join(lines) + sep).encode())
    temporary.replace(ledger)
    print(
        f"Verified the previous {len(historical)} artifacts and recorded {len(lines) - len(historical)} Phase 2 artifacts"
    )


if __name__ == "__main__":
    main()
