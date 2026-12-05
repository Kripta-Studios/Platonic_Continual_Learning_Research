"""Identify local checkpoints without network access or machine-specific paths."""
import hashlib
from pathlib import Path
import re


def identify(path):
    path = Path(path)
    parts = path.parts
    for i, part in enumerate(parts[:-1]):
        if part == "snapshots" and re.fullmatch(r"[a-f0-9]{40}", parts[i + 1]):
            return {"revision": parts[i + 1]}
    files = sorted(p for p in path.iterdir() if p.is_file() and
                   p.suffix.lower() in {".safetensors", ".bin", ".json", ".txt", ".model", ".tiktoken"})
    if not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise ValueError("Local checkpoint directory needs model weights")
    digests = {}
    for item in files:
        with item.open("rb") as source:
            digests[item.name] = hashlib.file_digest(source, "sha256").hexdigest()
    return {"revision": None, "local_files_sha256": digests}

