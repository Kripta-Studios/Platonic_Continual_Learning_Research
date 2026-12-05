"""Local command-line memory for the published E2 reader."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3

ARMS = ("jepa", "mpnet")
FIELDS = ("color", "access code")
DEFAULT_E2 = Path(__file__).resolve().parents[1] / "results" / "e2"
WIDTH = 768
MAX_TICK = 2**63 - 1


class PublishedModels:
    def __init__(self, arm, e2, device):
        import torch

        from .reader import digest

        summary = json.loads((e2 / "summary.json").read_text(encoding="utf-8"))
        manifest = json.loads((e2 / "manifest.json").read_text(encoding="utf-8"))
        if summary["stage"] != "e2" or manifest["stage"] != "e2":
            raise ValueError("Expected published E2 artifacts")
        self.arm = arm
        self.e2 = e2
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use --device cpu")
        self.device = device
        self.decoder = summary.get("decoder_alias", "qwen")
        self.weights = e2 / f"{arm}-projector.pt"
        self.checkpoints = manifest["checkpoints"]
        projector_sha256 = digest(self.weights)
        if projector_sha256 != summary["arms"][arm]["projector_sha256"]:
            raise ValueError("Projector hash differs from the E2 summary")
        identity = {
            "encoder": self.checkpoints[arm],
            "decoder": self.checkpoints[self.decoder],
            "projector_sha256": projector_sha256,
        }
        self.version = f"memory-cli/e2/{arm}/" + hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest()

    def verify_checkpoint(self, name, identify):
        actual = identify(name)
        expected = self.checkpoints[name]
        for field in ("release", "subdirectory", "config_sha256"):
            if actual[field] != expected[field]:
                raise ValueError(f"{name} checkpoint {field} differs from E2")
        if actual["revision"] is not None:
            if actual["revision"] != expected["revision"]:
                raise ValueError(f"{name} snapshot revision differs from E2")
            return
        if expected["revision"] is None:
            if actual["local_files_sha256"] != expected["local_files_sha256"]:
                raise ValueError(f"{name} local checkpoint files differ from E2")
            return
        inventory = self.e2 / "checkpoint-files.json"
        if not inventory.is_file():
            raise ValueError(f"Use the pinned {name} snapshot or supply an E2 checkpoint file inventory")
        expected_files = json.loads(inventory.read_text(encoding="utf-8"))[name]
        actual_files = actual["local_files_sha256"]
        if not expected_files or any(actual_files.get(file) != sha256 for file, sha256 in expected_files.items()):
            raise ValueError(f"{name} local checkpoint files differ from E2")
        extra_files = actual_files.keys() - expected_files.keys()
        if any(file.endswith((".safetensors", ".bin", ".index.json")) for file in extra_files):
            raise ValueError(f"{name} local checkpoint has extra weight files")

    def encode(self, evidence):
        from .models import Encoder
        from .reader import checkpoint_identity

        self.verify_checkpoint(self.arm, checkpoint_identity)
        return Encoder(self.arm, device=self.device).encode([evidence])

    def generate(self, question, vectors):
        from .reader import Projector, Reader, checkpoint_identity

        self.verify_checkpoint(self.decoder, checkpoint_identity)
        reader = Reader(self.device, self.decoder)
        projector = Projector(WIDTH, reader.embeddings.embedding_dim).to(self.device)
        projector.load_checkpoint(self.weights)
        projector.eval().requires_grad_(False)
        return reader.generate([{"question": question}], "latent", projector, vectors.float().to(self.device))[0]


def validate_evidence(subject, field, evidence):
    from .reader import COLORS

    prefix = f"The {field} of unit {subject} is "
    value = evidence[len(prefix):-1]
    if field == "color":
        valid = value in COLORS
    else:
        valid = re.fullmatch(r"[0-9]{4}", value) is not None
    if not evidence.startswith(prefix) or not evidence.endswith(".") or not valid:
        raise ValueError(f"Expected evidence of the form '{prefix}<value>.' with a supported value")


def run(args, model_factory=PublishedModels):
    from .latent_store import MemoryStore

    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", args.subject) is None:
        raise ValueError("Subject must be 1–32 ASCII letters, digits, underscores or hyphens, starting alphanumeric")
    if args.command == "write":
        validate_evidence(args.subject, args.field, args.evidence)
        models = model_factory(args.arm, args.e2, args.device)
        vectors = models.encode(args.evidence)
        if tuple(vectors.shape) != (1, WIDTH):
            raise ValueError(f"Expected one {WIDTH}-dimensional vector")
        with MemoryStore(args.db) as store:
            tick = store.append(args.subject, args.field, args.evidence, models.version, vectors)
        return {"status": "written", "tick": tick}

    with MemoryStore(args.db) as store:
        if args.command == "retract":
            tick = store.append(args.subject, args.field)
            return {"status": "no_active_record"} if tick is None else {"status": "retracted", "tick": tick}

        latest = store.latest(args.subject, args.field, args.as_of)
        if latest is None or latest[1] is None:
            return {"status": "no_active_record"}
        tick, version = latest
        models = model_factory(args.arm, args.e2, args.device)
        if models.version != version:
            raise ValueError("Active record uses a different E2 model bundle. Use the same arm and artifacts as write")
        vectors = store.read(version, [str(tick)])

    question = f"Which {args.field} is recorded for unit {args.subject}?"
    generation = models.generate(question, vectors)
    completion = generation["completion"]
    truncated = generation["truncated"]
    status = "incomplete" if truncated or not completion.strip() else "unverified"
    return {"status": status, "tick": tick, "completion": completion, "truncated": truncated}


def clock_tick(value):
    tick = int(value)
    if not 0 <= tick <= MAX_TICK:
        raise argparse.ArgumentTypeError(f"Expected a tick between 0 and {MAX_TICK}")
    return tick


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Local SQLite memory file")
    parser.add_argument("--arm", choices=ARMS, default="mpnet", help="E2 encoder and projector (default: mpnet)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Inference device (default: CUDA when available)")
    parser.add_argument("--e2", type=Path, default=DEFAULT_E2, help="Directory holding the published E2 artifacts")
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("write", help="Append exact evidence and its vector")
    ask = commands.add_parser("ask", help="Generate an unverified answer from an eligible vector")
    retract = commands.add_parser("retract", help="Append a retraction for an active key")
    for command in (write, ask, retract):
        command.add_argument("subject", help="Case-sensitive unit identifier")
        command.add_argument("field", choices=FIELDS)
    write.add_argument("evidence", help='Exact sentence, e.g. "The color of unit DEMO01 is blue."')
    ask.add_argument("--as-of", type=clock_tick, default=MAX_TICK, help="Inclusive database tick (default: latest)")
    args = parser.parse_args()
    try:
        result = run(args)
    except (OSError, ValueError, KeyError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f"pcl.memory_cli: {error}\n")
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
