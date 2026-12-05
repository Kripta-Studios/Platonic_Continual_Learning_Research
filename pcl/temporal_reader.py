"""Oracle temporal reader pilot. Run only on E2 arms passing the declared category gate."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random

import torch

from .latent_store import LatentStore
from .models import Encoder
from .reader import COLORS, Projector, Reader, checkpoint_identity, digest
from .stream import Event, Store


def transactions():
    rng = random.Random(1117)
    inserts, updates = [], []
    for i in range(64):
        old, new = rng.sample(COLORS, 2)
        subject = f"TQ{i:03d}"
        def event(tick, value, prior=None):
            return Event(world="temporal1117", event_id=f"record-{tick}", source_id=f"doc-{tick}",
                         subject=subject, relation="color", operation="replace" if prior else "insert",
                         valid_from=tick, observed_at=tick, value=value, kind="string",
                         polarity=True, predecessor=prior, protected=i >= 32)
        initial = event(i + 1, old)
        inserts.append(initial)
        if i < 32:
            updates.append(event(i + 65, new, initial.event_id))
    return inserts, updates


def sentence(event):
    return f"The color of unit {event.subject} is {event.value}."


def gate(summary, arm):
    group = summary["arms"][arm]["evaluation"]["category"]
    text = summary["controls"]["category"]["text"]
    intact = group["intact"]
    return (summary["decoder_unchanged"]
            and intact["exact"] / intact["n"] >= text["exact"] / text["n"] - 0.1
            and group["intact_minus_deranged"]["ci95"][0] > 0
            and intact["both_correct"] / intact["pairs"] >= 0.75)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=["mpnet", "jepa"])
    parser.add_argument("--e2", type=Path, default=Path("results/e2"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--phase", choices=["initial", "replacement"], required=True)
    args = parser.parse_args()
    summary = json.loads((args.e2 / "summary.json").read_text())
    if not gate(summary, args.arm):
        parser.error("Requested arm did not pass the oracle category gate")
    weights = args.e2 / f"{args.arm}-projector.pt"
    if digest(weights) != summary["arms"][args.arm]["projector_sha256"]:
        raise ValueError("Reader weights differ from E2")
    out = args.work / args.arm
    out.mkdir(exist_ok=True, parents=True)
    initial, replacement = transactions()
    store = Store(out / "events.jsonl")
    if args.phase == "initial" and store.tick != 0:
        parser.error("Use a fresh work directory for the initial phase")
    if args.phase == "replacement" and (store.tick != 64 or not (out / "initial.jsonl").exists()):
        parser.error("Finish the initial phase before applying replacements")
    new = initial if args.phase == "initial" else replacement
    encoder = Encoder(args.arm)
    identity = json.dumps(checkpoint_identity(args.arm), sort_keys=True).encode()
    version = args.arm + "/" + hashlib.sha256(identity).hexdigest()
    vectors = encoder.encode([sentence(event) for event in new])
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    with LatentStore(out / "memory.sqlite") as db:
        db.write(version, [e.event_id for e in new], vectors)
    store.commit(new)
    store = Store(out / "events.jsonl")
    panels = [(64, initial, "initial")] if args.phase == "initial" else [
        (96, replacement, "updated"), (96, initial[32:], "protected"),
        (64, initial[:32], "historical")]
    reader = Reader("cuda", summary.get("decoder_alias", "qwen"))
    projector = Projector(768, reader.embeddings.embedding_dim).cuda()
    projector.load_checkpoint(weights)
    projector.eval().requires_grad_(False)
    with LatentStore(out / "memory.sqlite") as db, (out / f"{args.phase}.jsonl").open("x") as log:
        for tick, truth, cohort in panels:
            eligible = {e.subject: e for e in store.eligible(store.tick, tick).values()}
            records = [eligible[target.subject] for target in truth]
            rows = [{"subject": target.subject, "answer": target.value,
                     "question": f"Which color is recorded for unit {target.subject}?",
                     "statement": sentence(record), "event_id": record.event_id, "as_of": tick,
                     "gold_event_id": target.event_id, "cohort": cohort, "arm": args.arm}
                    for target, record in zip(truth, records)]
            latent = db.read(version, [e.event_id for e in records]).float().cuda()
            for condition, proj, payload in [("text", None, None), ("latent", projector, latent)]:
                for pred in reader.predict(rows, condition, proj, payload):
                    log.write(json.dumps(pred) + "\n")


if __name__ == "__main__":
    main()

