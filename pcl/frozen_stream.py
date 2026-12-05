"""10,000-mutation frozen neural reader diagnostic with a live encoder switch."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import gc
import gzip
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .latent_store import LatentStore
from .models import Encoder
from .reader import COLORS, Projector, Reader, checkpoint_identity, digest, facts, write_json
from .stream import Event, Retriever, Store, canonical, chronological, opaque, tokens

SEED = 88022
BOOTSTRAP = 1000
SWITCH = 6000
FINAL = 11000
UNKNOWN = "unknown"
MUTATIONS = {"insert": 750, "replace": 200, "retract": 50}
ARMS = ("text", "native", "mixed-unaligned", "mixed-aligned")


def schedule(forbidden_codes):
    """Stratify each batch by field and operation, with independent RNG streams."""
    rng = random.Random(SEED)
    codes = iter(rng.sample(sorted({f"{i:04d}" for i in range(10000)} - set(forbidden_codes)), 5250))
    world = opaque("frozen-stream-v1", SEED)
    events, active = [], {}

    def emit(field, operation="insert", prior=None, protected=False):
        tick = len(events) + 1
        subject = prior.subject if prior else f"device-fs{opaque(world, tick)[:8]}"
        value = (None if operation == "retract" else next(codes) if field == "access code"
                 else rng.choice([color for color in COLORS if prior is None or color != prior.value]))
        event = Event(world, opaque(world, "event", tick), opaque(world, "source", tick), subject, field,
                      operation, tick, tick, value, None, True if value is not None else None,
                      "string" if value is not None else None, predecessor=prior.event_id if prior else None,
                      protected=protected)
        events.append(event)
        if operation == "retract":
            del active[event.binding]
        else:
            active[event.binding] = event

    for field in ("color", "access code"):
        for index in range(500):
            emit(field, protected=index < 100)
    assert len(active) == BOOTSTRAP
    for start in range(BOOTSTRAP, FINAL, 1000):
        for field in ("color", "access code"):
            candidates = [e for e in active.values() if e.relation == field and not e.protected]
            old = [e for e in candidates if e.valid_from <= SWITCH]
            # Deliberately retain some across-switch replacements/retractions in every later batch.
            forced = rng.sample(old, 24) if start >= SWITCH else []
            used = set(forced)
            pool = rng.sample([e for e in candidates if e not in used], 125 - len(forced))
            for _ in range(375):
                emit(field)
            for prior in forced[:12] + pool[:100 - len(forced[:12])]:
                emit(field, "replace", prior)
            for prior in forced[12:] + pool[100 - len(forced[:12]):]:
                emit(field, "retract", prior)
        assert Counter(e.operation for e in events[start:]) == MUTATIONS
    inserts = [e.subject for e in events if e.operation == "insert"]
    assert len(inserts) == len(set(inserts)) == 8500
    written_codes = [e.value for e in events if e.relation == "access code" and e.value is not None]
    assert len(written_codes) == len(set(written_codes)) == 5250
    assert not set(written_codes).intersection(forbidden_codes)
    return events


def sentence(event):
    if event.operation == "retract":
        return f"The {event.relation} of unit {event.subject} has been retracted."
    return f"The {event.relation} of unit {event.subject} is {event.value}."


@dataclass(frozen=True)
class Query:
    id: str
    cohort: str
    subject: str
    field: str
    cutoff: int
    at: int
    text: str
    answer: str
    evidence_id: str | None
    obsolete: str | None


def panel(events, cutoff):
    rng = random.Random(SEED + cutoff)
    recent = events[cutoff - 1000:cutoff]
    known = chronological(events, cutoff, cutoff)
    by_id = {e.event_id: e for e in events[:cutoff]}
    rows = []

    def add(cohort, event, at, obsolete=None, subject=None):
        subject = subject or event.subject
        truth = chronological(events, cutoff, at).get((subject, event.relation, None))
        rows.append(Query(opaque(SEED, cutoff, len(rows)), cohort, subject, event.relation, cutoff, at,
                          f"Which {event.relation} is recorded for unit {subject}?",
                          truth.value if truth else UNKNOWN, truth.event_id if truth else None, obsolete))

    for field in ("color", "access code"):
        inserts = [e for e in recent if e.relation == field and e.operation == "insert"]
        replacements = [e for e in recent if e.relation == field and e.operation == "replace"]
        retractions = [e for e in recent if e.relation == field and e.operation == "retract"]
        protected = [e for e in known.values() if e.relation == field and e.protected]
        if cutoff > SWITCH:
            replacements = [e for e in replacements if by_id[e.predecessor].valid_from <= SWITCH]
            retractions = [e for e in retractions if by_id[e.predecessor].valid_from <= SWITCH]
        for new in rng.sample(replacements, 4):
            old = by_id[new.predecessor]
            add("replaced-current", new, cutoff, old.value)
            add("historical-replacement", old, new.valid_from - 1, new.value)
        for retract in rng.sample(retractions, 4):
            old = by_id[retract.predecessor]
            add("retracted-current", retract, cutoff, old.value)
            add("historical-retraction", old, retract.valid_from - 1)
        for new in rng.sample(inserts, 4):
            add("acquired-current", new, cutoff)
            add("before-insert", new, new.valid_from - 1, new.value)
            suffix = opaque(SEED, cutoff, new.event_id, "unknown")[:8]
            add("never-observed", new, cutoff, subject=f"device-fsu{suffix}")
        for event in rng.sample(protected, 4):
            add("protected-current", event, cutoff)
    rng.shuffle(rows)
    assert len(rows) == 64
    return rows


def retrieve(index, query):
    # Rank the temporally eligible corpus before applying a fixed lexical acceptance rule.
    # The rule only uses the opaque ID token present in the question text.
    raw_ids = index.rank(query, limit=3)
    identity_terms = {token for token in tokens(query.text) if token.startswith("device-")}
    evidence = next((index.payload[event_id] for event_id in raw_ids
                     if identity_terms & set(tokens(sentence(index.payload[event_id])))), None)
    return raw_ids, evidence


def payload_digest(db, version, ids=None):
    checksum = hashlib.sha256()
    rows = db.db.execute("SELECT event, payload FROM vectors WHERE version=? ORDER BY event", (version,))
    for event_id, payload in rows:
        if ids is not None and event_id not in ids:
            continue
        checksum.update(event_id.encode())
        checksum.update(payload)
    return checksum.hexdigest()


def write_rows(path, rows):
    with path.open("wb") as target, gzip.GzipFile(fileobj=target, mode="wb", mtime=0) as zipped:
        for row in rows:
            zipped.write((canonical(row) + "\n").encode())


def store_stream(events, work, view, device, batch_size):
    from .view_search import render

    path = work / "events.jsonl"
    db_path = work / "memory.sqlite"
    started = time.perf_counter()
    store = Store(path)
    native_version = "mpnet/native"
    migration_version = "jepa/" + view
    native_encoder = Encoder("mpnet", device)
    assert all(not parameter.requires_grad for parameter in native_encoder.model.parameters())
    old_ids = {e.event_id for e in events[:SWITCH]}
    with LatentStore(db_path) as db:
        for offset in range(0, FINAL, 1000):
            if offset == SWITCH:
                old_digest = payload_digest(db, native_version, old_ids)
                migration_encoder = Encoder("jepa", device)
                assert all(not parameter.requires_grad for parameter in migration_encoder.model.parameters())
            group = events[offset:offset + 1000]
            ids = [e.event_id for e in group]
            db.write(native_version, ids, native_encoder.encode([sentence(e) for e in group], batch_size))
            if offset >= SWITCH:
                statements = [render(view, e.subject, e.relation, e.value)
                              if e.value is not None else sentence(e) for e in group]
                db.write(migration_version, ids, migration_encoder.encode(statements, batch_size))
            store.commit(group)
            print(f"Committed tick {store.tick} ({'JEPA + MPNet control' if offset >= SWITCH else 'MPNet'})", flush=True)
        assert payload_digest(db, native_version, old_ids) == old_digest
    del native_encoder, migration_encoder
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    # Reopen the event log and DB independently and verify cardinality by provenance.
    reopened = Store(path)
    assert reopened.events == store.events and reopened.revision == store.revision
    with LatentStore(db_path) as db:
        counts = dict(db.db.execute("SELECT version, COUNT(*) FROM vectors GROUP BY version"))
        assert counts == {native_version: FINAL, migration_version: FINAL - SWITCH}
        hashes = {version: payload_digest(db, version) for version in counts}
    print(f"Finished writes in {time.perf_counter() - started:.1f}s", flush=True)
    return native_version, migration_version, counts, hashes, old_digest


def stats(predictions):
    result = {}
    for row in predictions:
        groups = [f"{row['cutoff']}/{row['condition']}/{row['cohort']}/{row['field']}",
                  f"{row['cutoff']}/{row['condition']}", f"all/{row['condition']}",
                  f"all/{row['condition']}/{row['cohort']}/{row['field']}",
                  f"all/{row['condition']}/{row['evidence_epoch']}/{row['field']}"]
        for group in groups:
            counter = result.setdefault(group, Counter())
            counter.update(n=1, exact=row["correct"], unknown_n=row["answer"] == UNKNOWN,
                           unknown_exact=row["answer"] == UNKNOWN and row["correct"],
                           obsolete_n=row["obsolete"] is not None, obsolete_exact=row["obsolete_exact"],
                           truncated=row.get("truncated", False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/frozen_stream"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--selected-map", type=Path, default=Path("results/view_search/selected-map-10.npz"))
    parser.add_argument("--alignment-facts", type=Path, default=Path("results/view_search/facts.jsonl"))
    parser.add_argument("--encoder-batch", type=int, default=96)
    parser.add_argument("--decoder-batch", type=int, default=32)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.selected_map, allow_pickle=False) as data:
        transform = data["matrix"]
        offset = data["offset"]
        view = str(data["view"].item())
    reserved = {row["answer"]
                for row in map(json.loads, args.alignment_facts.read_text(encoding="utf-8").splitlines())
                if row["field"] == "access code"}
    reserved.update(row["answer"] for row in facts("e2") if row["family"] == "code")
    events = schedule(reserved)
    if (args.work / "events.jsonl").exists() or (args.work / "memory.sqlite").exists():
        parser.error("Use a fresh --work directory.")
    native, migration, counts, payload_before, old_digest = store_stream(
        events, args.work, view, args.device, args.encoder_batch)
    reader = Reader(args.device)
    projector_path = Path("results/e2/mpnet-projector.pt")
    projector = Projector(768, reader.embeddings.embedding_dim).to(args.device)
    projector.load_checkpoint(projector_path)
    projector.eval().requires_grad_(False)
    decoder_before = reader.fingerprint()
    assert all(not p.requires_grad for p in reader.decoder.parameters())
    query_rows, ranked_rows, predictions = [], [], []
    commit_log = (args.work / "events.jsonl").read_text(encoding="utf-8").splitlines()
    store = Store()
    with LatentStore(args.work / "memory.sqlite") as db:
        for line in commit_log:
            transaction = json.loads(line)
            store.commit([Event(**e) for e in transaction["events"]])
            assert store.revision == transaction["revision"]
            if store.tick <= BOOTSTRAP:
                continue
            queries = panel(events, store.tick)
            index = Retriever(store)
            matched, missing = [], []
            for query in queries:
                raw, evidence = retrieve(index, query)
                event_id = evidence.event_id if evidence else None
                available = [e.event_id for e in store.eligible(query.cutoff, query.at, query.subject).values()]
                assert available == ([query.evidence_id] if query.evidence_id else [])
                assert (query.answer != UNKNOWN) == bool(query.evidence_id)
                row = {**asdict(query), "question": query.text, "retrieved_id": event_id,
                       "statement": sentence(evidence) if evidence else "",
                       "evidence_epoch": ("post-switch" if evidence.valid_from > SWITCH else "pre-switch")
                       if evidence else "no-evidence"}
                (matched if evidence else missing).append(row)
                query_rows.append(asdict(query))
                ranked_rows.append({"id": query.id, "cutoff": query.cutoff, "at": query.at,
                                    "ranked_ids": raw, "accepted_id": event_id, "oracle_id": query.evidence_id,
                                    "eligible_count": int(((index.observed <= query.cutoff) &
                                                           (index.start <= query.at) & (query.at < index.end)).sum()),
                                    "eligible_subject_ids": available,
                                    "encoder": (migration if evidence.valid_from > SWITCH else native) if evidence else None,
                                    "age": query.at - evidence.valid_from if evidence else None})
                store_completion = store.events[available[0]].value if available else UNKNOWN
                prediction = {"completion": store_completion}
                predictions.append(result(row, "storage-truth", prediction))
                predictions.append(result(row, "lexical-lookup", {"completion": evidence.value if evidence else UNKNOWN}))

            def infer(rows, evidence, vectors=None):
                return reader.generate(rows, evidence, projector if vectors is not None else None,
                                       vectors, args.decoder_batch)

            def record(rows, condition, outputs):
                predictions.extend(result(row, condition, output) for row, output in zip(rows, outputs, strict=True))

            if missing:
                empty = infer(missing, "empty")
                for condition in ARMS:
                    record(missing, condition, empty)
            if matched:
                record(matched, "text", infer(matched, "text"))
                ids = [row["retrieved_id"] for row in matched]
                vectors = db.read(native, ids).float().to(args.device)
                native_outputs = infer(matched, "latent", vectors)
                record(matched, "native", native_outputs)
                post = [i for i, event_id in enumerate(ids) if store.events[event_id].valid_from > SWITCH]
                if not post:
                    for condition in ARMS[2:]:
                        record(matched, condition, native_outputs)
                else:
                    new_vectors = db.read(migration, [ids[i] for i in post]).float()
                    post_rows = [matched[i] for i in post]
                    pre = set(range(len(matched))) - set(post)
                    for condition, source in (
                        ("mixed-unaligned", new_vectors),
                        ("mixed-aligned", torch.from_numpy((new_vectors.numpy() @ transform + offset).astype(np.float32))),
                    ):
                        record(post_rows, condition, infer(post_rows, "latent", source.to(args.device)))
                        record([matched[i] for i in sorted(pre)], condition, [native_outputs[i] for i in sorted(pre)])
            print(f"Evaluated tick {store.tick} ({len(queries)} questions)", flush=True)
        assert {version: payload_digest(db, version) for version in counts} == payload_before
    decoder_after = reader.fingerprint()
    assert decoder_after == decoder_before
    for name, rows in (("events", map(asdict, events)), ("questions", query_rows),
                       ("ranked", ranked_rows), ("predictions", predictions)):
        write_rows(args.out / f"{name}.jsonl.gz", rows)
    recall = {}
    for row in ranked_rows:
        group = recall.setdefault(str(row["cutoff"]), Counter())
        group.update(n=1, answerable=row["oracle_id"] is not None,
                     support_recall=row["oracle_id"] is not None and row["oracle_id"] == row["accepted_id"],
                     correct_empty=row["oracle_id"] is None and row["accepted_id"] is None,
                     false_evidence=row["oracle_id"] is None and row["accepted_id"] is not None)
    write_json(args.out / "report.json", {
        "seed": SEED, "device": args.device, "bootstrap": BOOTSTRAP, "switch_after_tick": SWITCH,
        "final_tick": FINAL, "mutations": dict(Counter(e.operation for e in events[BOOTSTRAP:])),
        "checkpoints": {arm: checkpoint_identity(arm) for arm in ("mpnet", "jepa", "qwen")},
        "decoder_sha256_before_and_after": decoder_after, "projector_sha256": digest(projector_path),
        "map_sha256": digest(args.selected_map), "view": view, "reserved_code_count": len(reserved),
        "alignment_facts_sha256": digest(args.alignment_facts),
        "payload_row_counts": counts, "payload_sha256_before_and_after": payload_before,
        "pre_switch_payload_sha256_before_and_after_switch": old_digest,
        "reopened_event_revision": store.revision, "event_log_sha256": digest(args.work / "events.jsonl"),
        "retrieval": recall, "counts": stats(predictions),
        "artifact_sha256": {file.name: digest(file) for file in sorted(args.out.glob("*.jsonl.gz"))},
    })


def result(row, condition, output):
    completion = output["completion"].strip()
    return {**output, "condition": condition, "question_id": row["id"], "cutoff": row["cutoff"],
            "at": row["at"], "cohort": row["cohort"], "field": row["field"],
            "retrieved_id": row["retrieved_id"], "answer": row["answer"], "obsolete": row["obsolete"],
            "evidence_epoch": row.get("evidence_epoch"),
            "correct": completion == row["answer"],
            "obsolete_exact": row["obsolete"] is not None and completion == row["obsolete"]}


if __name__ == "__main__":
    main()
