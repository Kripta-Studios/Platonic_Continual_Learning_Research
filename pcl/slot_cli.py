"""Write, read or retract four-digit facts through a frozen token-level interface."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .exact_codes import FIELD, MAX_TICK, ROOT, pack, validate_subject
from .latent_store import MemoryStore
from .learned_codes import generate_slots, ingest
from .models import Encoder
from .reader import Reader, checkpoint_identity, digest


def run(args):
    validate_subject(args.subject)
    with MemoryStore(args.db) as store:
        if args.command == "retract":
            tick = store.append(args.subject, FIELD)
            return {"status": "retracted" if tick is not None else "no_active_record", "tick": tick}
        if args.command == "ask":
            latest = store.latest(args.subject, FIELD, args.as_of)
            if latest is None or latest[1] is None:
                return {"status": "no_active_record", "completion": None}
        with np.load(args.map, allow_pickle=False) as data:
            expected = json.loads(data["checkpoints"].item())
        if expected != {name: checkpoint_identity(name) for name in ("jepa", "qwen")}:
            raise ValueError("The chosen map was fitted with different encoder or decoder weights")
        version = "digit-slots/" + digest(args.map)
        if args.command == "write":
            pack(args.value)
            encoder = Encoder("jepa", args.device)
            x = ingest(encoder, [{"subject": args.subject, "value": args.value}], 1)
            tick = store.append(args.subject, FIELD, "four contextual digit vectors", version, x.flatten(1))
            return {"status": "written", "tick": tick}
        tick, saved_version = latest
        if saved_version != version:
            raise ValueError("The chosen map or model differs from the version used at write time")
        x = store.read(version, [str(tick)]).float().reshape(1, 4, -1)
    with np.load(args.map, allow_pickle=False) as data:
        slots = x @ torch.from_numpy(data["weight"]) + torch.from_numpy(data["offset"])
    question = {"question": f"Which access code is recorded for unit {args.subject}?",
                "evidence_subject": args.subject}
    pred, = generate_slots(Reader(args.device), [question], slots, 1)
    return {"status": "answered", "tick": tick, "completion": pred["completion"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--map", type=Path, default=ROOT / "results/slot_stream/digit-map.npz")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("write", "ask", "retract"):
        command = commands.add_parser(action)
        command.add_argument("subject")
        if action == "write":
            command.add_argument("value")
        if action == "ask":
            command.add_argument("--as-of", type=int, default=MAX_TICK)
    print(json.dumps(run(parser.parse_args())))


if __name__ == "__main__":
    main()
