"""Offline, versioned storage for exact four-digit access-code strings."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3

MAX_TICK = 2**63 - 1
UNKNOWN = "unknown"
FIELD = "access code"
SEED = 39464
ROOT = Path(__file__).resolve().parents[1]


def pack(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9]{4}", value) is None:
        raise ValueError("Access code must contain exactly four ASCII digits")
    return int(value).to_bytes(2, "big")


def unpack(payload):
    if len(payload) != 2 or (value := int.from_bytes(payload, "big")) > 9999:
        raise ValueError("Invalid packed access code")
    return f"{value:04d}"


def validate_subject(subject):
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", subject) is None:
        raise ValueError("Subject must be 1–32 ASCII letters, digits, underscores or hyphens")


class PackedCodes:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        try:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS access_code_events (
                    tick INTEGER PRIMARY KEY,
                    event_id TEXT UNIQUE NOT NULL,
                    subject TEXT NOT NULL,
                    payload BLOB CHECK(payload IS NULL OR (typeof(payload) = 'blob' AND length(payload) = 2))
                );
                CREATE INDEX IF NOT EXISTS access_code_key_clock
                    ON access_code_events(subject, tick DESC);
            """)
        except sqlite3.Error:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def append(self, subject, value=None):
        validate_subject(subject)
        payload = None if value is None else pack(value)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if payload is None and self.lookup(subject)["completion"] is None:
                return None
            tick, = self.db.execute(
                "SELECT coalesce(max(tick), 0) + 1 FROM access_code_events"
            ).fetchone()
            self.db.execute("INSERT INTO access_code_events VALUES (?, ?, ?, ?)",
                            (tick, f"local:{tick}", subject, payload))
        return tick

    def lookup(self, subject, as_of=MAX_TICK):
        validate_subject(subject)
        if not 0 <= as_of <= MAX_TICK:
            raise ValueError("Tick out of range")
        result = self.db.execute("""
            SELECT tick, payload FROM access_code_events
            WHERE subject = ? AND tick <= ? ORDER BY tick DESC LIMIT 1
        """, (subject, as_of)).fetchone()
        if result is None or result[1] is None:
            return {"status": "no_active_record", "completion": None}
        return {"status": "exact", "tick": result[0], "completion": unpack(result[1])}

    def import_stream(self, events):
        """Keep source event IDs and clock ticks while translating only access codes."""
        records = (
            (event["observed_at"], event["event_id"], event["subject"],
             None if event["operation"] == "retract" else pack(event["value"]))
            for event in events if event["relation"] == FIELD
        )
        with self.db:
            self.db.executemany("INSERT INTO access_code_events VALUES (?, ?, ?, ?)", records)

    def by_event(self, event_id):
        row = self.db.execute(
            "SELECT payload FROM access_code_events WHERE event_id = ?", (event_id,)
        ).fetchone()
        if row is None or row[0] is None:
            raise ValueError(f"No stored payload for accepted event {event_id}")
        return unpack(row[0])


def read_rows(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def write_archive(path, rows):
    with path.open("wb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as data:
        for row in rows:
            data.write((json.dumps(row, ensure_ascii=True) + "\n").encode())


def evaluate(outputs):
    counts = {}
    for row in outputs:
        keys = (
            f"all/{row['condition']}",
            f"{row['cohort']}/{row['condition']}",
            f"{row['stratum']}/{row['condition']}",
        )
        for key in keys:
            counter = counts.setdefault(key, Counter())
            counter.update(n=1, correct=row["correct"], answerable_n=row["answer"] != UNKNOWN,
                           answerable_correct=row["answer"] != UNKNOWN and row["correct"])
    return counts


def scored(row, arm, completion, **metadata):
    return {**row, **metadata, "condition": arm, "completion": completion,
            "correct": isinstance(completion, str) and completion.strip() == row["answer"]}


def stream_study(args):
    paths = {name: args.stream / f"{name}.jsonl.gz"
             for name in ("events", "questions", "ranked", "predictions")}
    events = read_rows(paths["events"])
    questions = [row for row in read_rows(paths["questions"]) if row["field"] == FIELD]
    ranked = {row["id"]: row for row in read_rows(paths["ranked"])}
    comparison = {}
    for row in read_rows(paths["predictions"]):
        if row["field"] == FIELD:
            comparison.setdefault(row["question_id"], {})[row["condition"]] = row
    args.out.mkdir(parents=True, exist_ok=True)
    with PackedCodes(args.db) as store:
        store.import_stream(events)
        count, n_bytes = store.db.execute("SELECT COUNT(payload), SUM(length(payload)) FROM access_code_events").fetchone()
    outputs = []
    with PackedCodes(args.db) as store:
        for row in questions:
            accepted = ranked[row["id"]]["accepted_id"]
            completion = store.by_event(accepted) if accepted is not None else UNKNOWN
            stratum = ("missing" if row["answer"] == UNKNOWN else
                       "leading-zero" if row["answer"].startswith("0") else "other")
            row = {**row, "accepted_id": accepted, "stratum": stratum}
            outputs.append(scored(row, "packed", completion))
            for arm, original in comparison[row["id"]].items():
                assert original["retrieved_id"] == accepted
                outputs.append(scored(row, arm, original["completion"]))
    write_archive(args.out / "stream-predictions.jsonl.gz", outputs)
    write_json(args.out / "stream-report.json", {
        "source_sha256": {name: sha256(path) for name, path in paths.items()},
        "implementation_sha256": sha256(Path(__file__)),
        "questions": len(questions), "payloads": count, "payload_bytes": n_bytes,
        "summary": evaluate(outputs),
    })


def fresh_cases(forbidden):
    rng = random.Random(SEED)
    values = {}
    for leading in (True, False):
        pool = [f"{i:04d}" for i in (range(1000) if leading else range(1000, 10000))
                if f"{i:04d}" not in forbidden and i != 739]
        values[leading] = iter((["0739"] if leading else []) + rng.sample(pool, 63 if leading else 64))
    return [
        (f"exact-{i:03d}", next(values[i % 2 == 0]), next(values[i % 2 == 0]))
        for i in range(64)
    ]


def fresh_study(args):
    from .frozen_stream import schedule
    from .models import Encoder
    from .reader import Projector, Reader, checkpoint_identity
    from .latent_store import LatentStore

    import torch

    torch.set_num_threads(6)
    sources = [ROOT / "results/e2/facts.jsonl", ROOT / "results/view_search/facts.jsonl"]
    reserved = {row["answer"] for source in sources for row in read_rows(source) if row["family"] == "code"}
    forbidden = reserved | {e.value for e in schedule(reserved) if e.relation == FIELD and e.value is not None}
    cases = fresh_cases(forbidden)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "fresh-plan.json", [
        {"subject": subject, "write": original, "replace": replacement}
        for subject, original, replacement in cases
    ])
    observations = []
    writes = {}
    for subject, original, replacement in cases:
        def observe(cohort, label, as_of=MAX_TICK):
            with PackedCodes(args.db) as store:
                readback = store.lookup(subject, as_of)
            observations.append(({
                "id": f"{subject}/{cohort}", "cohort": cohort, "subject": subject,
                "stratum": "leading-zero" if original.startswith("0") else "other",
                "question": f"Which access code is recorded for unit {subject}?",
                "answer": label, "at": as_of if as_of != MAX_TICK else None,
            }, readback))
        with PackedCodes(args.db) as store:
            first = store.append(subject, original)
        writes[first] = (subject, original)
        observe("after-write", original)
        with PackedCodes(args.db) as store:
            second = store.append(subject, replacement)
        writes[second] = (subject, replacement)
        observe("after-replacement", replacement)
        observe("historical-replacement", original, first)
        with PackedCodes(args.db) as store:
            store.append(subject)
        observe("after-retract", UNKNOWN)
        observe("historical-retraction", replacement, second)
        observe("before-write", UNKNOWN, first - 1)

    outputs = [scored(row, "packed", readback["completion"] or UNKNOWN,
                      retrieved_tick=readback.get("tick")) for row, readback in observations]
    present = [(row, record) for row, record in observations if record["completion"] is not None]
    missing = [{"question": row["question"]} for row, record in observations if record["completion"] is None]
    # The same eligible write has the same question at every temporal read.
    present_by_tick = {record["tick"]: (row, record) for row, record in present}
    ticks_in_order = list(present_by_tick)
    print(f"Committed and reopened {len(writes)} packed writes", flush=True)
    reader = Reader(args.device)
    if args.device == "cpu":
        reader.decoder.to(torch.bfloat16)
        reader.dtype = torch.bfloat16

    reconstructed = [(row["question"], sentence(row["subject"], record["completion"]))
                     for row, record in present_by_tick.values()]
    oracle = [(row["question"], sentence(row["subject"], row["answer"]))
              for row, _ in present_by_tick.values()]
    unique_text = list(dict.fromkeys(reconstructed + oracle))
    text_results = reader.generate([{"question": q, "statement": s} for q, s in unique_text],
                                   "text", batch_size=args.batch_size)
    text_outputs = dict(zip(unique_text, text_results, strict=True))
    neural_outputs = {
        "packed-to-qwen": [text_outputs[key] for key in reconstructed],
        "literal-oracle": [text_outputs[key] for key in oracle],
    }
    print("Completed packed-text and literal-text generation", flush=True)
    empty_questions = list(dict.fromkeys(row["question"] for row in missing))
    empty = dict(zip(empty_questions, reader.generate([{"question": q} for q in empty_questions],
                     "empty", batch_size=args.batch_size), strict=True))
    # Persist vectors under the committed tick and reopen before reading them.
    vector_db = args.db.with_name(args.db.stem + "-neural.sqlite")
    ticks = [str(tick) for tick in writes]
    evidence = [sentence(subject, value) for subject, value in writes.values()]
    questions = [{"question": row["question"]} for row, _ in present_by_tick.values()]
    model_ids = {}
    for arm in ("mpnet", "jepa"):
        encoder = Encoder(arm, args.device)
        vectors = encoder.encode(evidence, args.batch_size)
        del encoder
        with LatentStore(vector_db) as store:
            store.write(arm, ticks, vectors)
        with LatentStore(vector_db) as store:
            vectors = store.read(arm, [str(tick) for tick in ticks_in_order])
        weights = ROOT / f"results/e2/{arm}-projector.pt"
        projector = Projector(vectors.shape[1], reader.decoder.config.hidden_size)
        projector.load_checkpoint(weights)
        projector.to(args.device).eval().requires_grad_(False)
        neural_outputs[arm] = reader.generate(questions, "latent", projector,
                                              vectors.float().to(args.device), args.batch_size)
        print(f"Completed {arm} generation from reopened vectors", flush=True)
        model_ids[arm] = {"checkpoint": checkpoint_identity(arm), "projector_sha256": sha256(weights)}
    for arm, generated in neural_outputs.items():
        scored_present = dict(zip(ticks_in_order, generated, strict=True))
        for row, record in observations:
            output = dict(empty[row["question"]] if record["completion"] is None
                          else scored_present[record["tick"]])
            output.pop("condition")
            completion = output.pop("completion")
            outputs.append(scored(row, arm, completion, retrieved_tick=record.get("tick"), **output))

    write_archive(args.out / "fresh-predictions.jsonl.gz", outputs)
    write_json(args.out / "fresh-report.json", {
        "seed": SEED, "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "torch": torch.__version__, "decoder_dtype": str(reader.dtype), "batch_size": args.batch_size, "subjects": len(cases),
        "questions": len(observations), "payloads": len(writes), "payload_bytes": 2 * len(writes),
        "implementation_sha256": sha256(Path(__file__)),
        "source_sha256": {source.parent.name: sha256(source) for source in sources},
        "literal_0739_already_in_reference_pool": "0739" in forbidden,
        "model_provenance": {**model_ids, "qwen": checkpoint_identity("qwen")},
        "summary": evaluate(outputs),
    })


def sentence(subject, value):
    return f"The access code of unit {subject} is {value}."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Local SQLite memory file")
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("write", help="Persist a four-digit access code")
    ask = commands.add_parser("ask", help="Read the exact code from an eligible version")
    retract = commands.add_parser("retract", help="Append a retraction for an active subject")
    for command in (write, ask, retract):
        command.add_argument("subject")
    write.add_argument("code")
    ask.add_argument("--as-of", type=int, default=MAX_TICK)
    stream = commands.add_parser("study-stream", help="Replay archived retrieval IDs using packed payloads")
    stream.add_argument("--stream", type=Path, default=ROOT / "results/frozen_stream")
    fresh = commands.add_parser("study-fresh", help="Compare packed and frozen neural readouts")
    fresh.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    fresh.add_argument("--batch-size", type=int, default=32)
    for command in (stream, fresh):
        command.add_argument("--out", type=Path, default=ROOT / "results/exact_codes")
    args = parser.parse_args()
    try:
        if args.command == "study-stream":
            stream_study(args)
            return
        if args.command == "study-fresh":
            fresh_study(args)
            return
        with PackedCodes(args.db) as store:
            if args.command == "ask":
                result = store.lookup(args.subject, args.as_of)
            else:
                tick = store.append(args.subject, args.code if args.command == "write" else None)
                status = "written" if args.command == "write" else "retracted"
                result = {"status": status, "tick": tick} if tick is not None else {"status": "no_active_record"}
        print(json.dumps(result, ensure_ascii=True))
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"pcl.exact_codes: {error}\n")


if __name__ == "__main__":
    main()
