"""Verified calibration and world blocks for resumable frozen temporal inference."""

import gzip
import hashlib
import io
import json
import zipfile


BLOCK_SIZE = 8
# Calibration published by the 381ab25 CUDA run before the budget amendment.
PREVIOUS_CAL = {
    "support-calibration-paired.jsonl.gz": "b1b64894280b16af7dcef0c5dc53e145a2e9aca62d88e29b041c4d701809cec0",
    "support-calibration.json": "b72761a7cde1418f521d4a7b29ac2de654d7940123d8c4ea0e630c490a7a219c",
    "support-frozen.json": "434e5e7521b0deffff1d0f7cdec3bb21dbebfdfdcd4cb9fcdb2f8fd80e8e5549",
}


def directory(out, lock, device):
    identity = hashlib.sha256(
        json.dumps([lock, str(device)], sort_keys=True).encode()
    ).hexdigest()
    return out.parent / "exploratory" / out.name / "temp-checkpoints" / identity


def publish_calibration(source, out, work):
    """Keep one complete recoverable bundle before publishing individual files."""
    from scripts.lock_phase3 import atomic

    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name in PREVIOUS_CAL:
            archive.writestr(name, (source / name).read_bytes())
    atomic(work / "calibration.zip", data.getvalue())
    return restore_calibration(out, work)


def restore_calibration(out, work):
    from scripts.lock_phase3 import atomic, sha

    with zipfile.ZipFile(work / "calibration.zip") as archive:
        if sorted(archive.namelist()) != sorted(PREVIOUS_CAL):
            raise ValueError("Incomplete checkpoint calibration")
        files = {name: archive.read(name) for name in PREVIOUS_CAL}
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    for name, digest in hashes.items():
        if (out / name).exists() and sha(out / name) != digest:
            raise ValueError(f"Changed calibration file: {name}")
    for name, raw in files.items():
        if not (out / name).exists():
            atomic(out / name, raw)
    return hashes


def test_specs(worlds):
    for w in worlds:
        for kind in ("omission", "misbinding"):
            for noise in (0, 0.1, 0.25):
                yield w, noise, kind, 1, 0
        for noise in (0.1, 0.25):
            for rho in (0.0, 0.5):
                yield w, noise, "omission", 2, rho


def check_rows(rows, worlds):
    # Check every position, including the sensitivity panel, before reuse.
    expected = (
        (w["seed"], w["item"], w["world"], w["split"], noise, kind, k, rho, q["stratum"], q["truth"])
        for w, noise, kind, k, rho in test_specs(worlds)
        for q in w["queries"]
    )
    fields = ("seed", "item", "world", "split", "noise", "noise_kind", "k", "rho", "stratum", "truth")
    for row, key in zip(rows, expected, strict=True):
        if tuple(row[field] for field in fields) != key:
            raise ValueError("Temporal block row does not match the registered test grid")


def save_block(path, rows, worlds, identity, elapsed_seconds):
    from scripts.lock_phase3 import atomic

    check_rows(rows, worlds)
    body = b"".join(json.dumps(r, allow_nan=False).encode() + b"\n" for r in rows)
    header = dict(identity=identity, rows_sha256=hashlib.sha256(body).hexdigest(),
                  elapsed_seconds=elapsed_seconds, world_count=len(worlds))
    data = json.dumps(header, sort_keys=True).encode() + b"\n" + body
    atomic(path, gzip.compress(data, compresslevel=3, mtime=0))


def load_block(path, worlds, identity):
    header, body = gzip.decompress(path.read_bytes()).split(b"\n", 1)
    metadata = json.loads(header)
    if (metadata["identity"] != identity or metadata["world_count"] != len(worlds)
            or metadata["rows_sha256"] != hashlib.sha256(body).hexdigest()):
        raise ValueError(f"Temporal checkpoint identity or digest mismatch: {path.name}")
    rows = [json.loads(line) for line in body.splitlines()]
    check_rows(rows, worlds)
    return rows
