"""Deterministic synchronous event store and CPU stream benchmark."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

REVISION = "pcl-stream-v1"
UNKNOWN = "unknown"
FACT_KINDS = ("novel-string", "novel-binding")
FAMILIES = ("current", "historical", "replaced", "retracted", "never-observed", "future-before-insert", "two-hop", "protected")
TEMPLATES = {
    "bootstrap": ("Report {relation} at {subject}.", "Trace {subject} through link to {relation}."),
    "validation": ("For {subject}, give its {relation}.", "Follow the link from {subject} and give {relation}."),
    "pilot": ("Which {relation} belongs to {subject}?", "Which {relation} lies one link beyond {subject}?"),
    "final": ("What is {relation} of {subject}?", "What is {relation} at the destination of {subject}?"),
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def opaque(*parts):
    return digest(parts)[:20]


@dataclass(frozen=True)
class Event:
    world: str
    event_id: str
    source_id: str
    subject: str
    relation: str
    operation: str
    valid_from: int
    observed_at: int
    value: str | int | None = None
    unit: str | None = None
    polarity: bool | None = None
    kind: str | None = None
    edge: str | None = None
    predecessor: str | None = None
    protected: bool = False

    @property
    def binding(self):
        return self.subject, self.relation, self.edge

    @property
    def answer(self):
        return canonical([self.value, self.unit, self.polarity, self.kind])


@dataclass(frozen=True)
class Version:
    event: Event
    end: int | None = None


class Store:
    """Single-writer store. Atomic file replacement commits each batch and its revision."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self.events = {}
        self.versions = {}
        self.by_subject = {}
        self.active = {}
        self.world = None
        self.tick = 0
        self.revision = digest([REVISION])
        if self.path is not None and self.path.exists():
            with self.path.open(encoding="utf-8") as source:
                for line in source:
                    transaction = json.loads(line)
                    self._commit([Event(**item) for item in transaction["events"]], persist=False)
                    if (self.tick, self.revision) != (transaction["offset"], transaction["revision"]):
                        raise ValueError("Committed offset or index revision mismatch")

    def commit(self, events):
        self._commit(events, persist=True)

    def _commit(self, events, persist):
        known = self.events.copy()
        versions = self.versions.copy()
        by_subject = self.by_subject.copy()
        active = self.active.copy()
        world, tick, revision = self.world, self.tick, self.revision
        accepted = []
        for event in events:
            prior = known.get(event.event_id)
            if prior is not None:
                if prior != event:
                    raise ValueError("Conflicting event ID")
                continue
            if world is None:
                world = event.world
            if event.world != world or event.observed_at != tick + 1 or event.valid_from != event.observed_at:
                raise ValueError("Expected strictly ordered synchronous events in a single world")
            if event.operation not in {"insert", "replace", "retract"}:
                raise ValueError("Unknown operation")
            if (event.relation == "links") != (event.edge is not None):
                raise ValueError("The multi-valued links relation requires an edge ID")
            previous = active.get(event.binding)
            if event.operation == "insert":
                if previous is not None or event.predecessor is not None:
                    raise ValueError("Insert requires an inactive binding")
            elif previous is None or previous != event.predecessor or known[previous].protected or event.protected:
                raise ValueError("Mutation requires an eligible active predecessor")
            if event.operation == "retract":
                if any(value is not None for value in (event.value, event.kind, event.unit, event.polarity)):
                    raise ValueError("Retraction cannot supply a value")
            elif (
                event.kind not in {"string", "entity", "integer"}
                or type(event.value) is not (int if event.kind == "integer" else str)
                or type(event.polarity) is not bool
                or (event.unit is not None and not isinstance(event.unit, str))
            ):
                raise ValueError("Missing or invalid typed value")
            if previous is not None:
                versions[previous] = replace(versions[previous], end=event.valid_from)
                del active[event.binding]
            if event.operation != "retract":
                active[event.binding] = event.event_id
                versions[event.event_id] = Version(event)
                by_subject[event.subject] = (*by_subject.get(event.subject, ()), event.event_id)
            known[event.event_id] = event
            tick = event.observed_at
            revision = digest([revision, asdict(event)])
            accepted.append(asdict(event))
        if accepted and self.path is not None and persist:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(".pending")
            with temp.open("wb") as target:
                if self.path.exists():
                    with self.path.open("rb") as source:
                        for line in source:
                            target.write(line)
                target.write((canonical({"events": accepted, "offset": tick, "revision": revision}) + "\n").encode())
                target.flush()
                os.fsync(target.fileno())
            os.replace(temp, self.path)
        self.events, self.versions, self.active = known, versions, active
        self.by_subject = by_subject
        self.world, self.tick, self.revision = world, tick, revision

    def eligible(self, cutoff, at, subject=None):
        if not 0 <= at <= cutoff <= self.tick:
            raise ValueError("Expected 0 <= query time <= cutoff <= committed tick")
        records = (
            self.versions.items() if subject is None else
            ((event_id, self.versions[event_id]) for event_id in self.by_subject.get(subject, ()))
        )
        return {
            event_id: version.event for event_id, version in records
            if version.event.observed_at <= cutoff and version.event.valid_from <= at
            and (version.end is None or at < version.end)
        }


def chronological(events, cutoff, at):
    """Independent scoring path. Apply only events visible and effective at the query time."""
    state = {}
    for event in events:
        if event.observed_at > cutoff or event.valid_from > at:
            break
        if event.operation == "retract":
            del state[event.binding]
        else:
            state[event.binding] = event
    return state


@dataclass(frozen=True)
class Question:
    question_id: str
    panel: str
    family: str
    stratum: str
    subject: str
    relation: str
    cutoff: int
    at: int
    text: str
    answer: str
    supports: tuple
    obsolete_answer: str | None = None


def solve(records, subject, relation, two_hop=False):
    rows = list(records)
    targets = {}
    for row in rows:
        if row.relation == relation:
            targets.setdefault(row.subject, []).append(row)
    if two_hop:
        candidates = [
            (target.answer, (link.event_id, target.event_id))
            for link in rows if link.subject == subject and link.relation in {"link", "links"} and link.polarity
            for target in targets.get(link.value, [])
        ]
    else:
        candidates = [(row.answer, (row.event_id,)) for row in targets.get(subject, [])]
    if not candidates:
        return UNKNOWN, ()
    answers = {answer for answer, _ in candidates}
    if len(answers) != 1:
        raise ValueError("Ambiguous query has conflicting supported answers")
    return candidates[0][0], tuple(sorted({tuple(sorted(support)) for _, support in candidates}))


def schedule(seed, partition):
    world = opaque(REVISION, seed, partition, "world")
    selection = random.Random(opaque(world, "selection"))
    values = random.Random(opaque(world, "values"))
    entities = random.Random(opaque(world, "entities"))
    events, active, strata = [], {}, {}
    batches = []
    available = set()
    links = []
    relay_subjects = []

    def subject():
        return f"device-{entities.getrandbits(64):016x}"

    def emit(who, relation="code", operation="insert", value=None, protected=False):
        tick = len(events) + 1
        key = (who, relation, None)
        prior = active.get(key)
        if operation != "retract":
            if value is None:
                stratum = strata[who]
                value = (
                    f"tag-{partition}-{values.getrandbits(80):020x}"
                    if stratum == "novel-string" else f"pool-{values.randrange(512):04d}"
                )
                while prior is not None and prior.value == value:
                    value = f"pool-{values.randrange(512):04d}"
            kind, polarity = ("entity" if relation == "link" else "string"), True
        else:
            value = kind = polarity = None
        event = Event(world, opaque(world, "event", tick), opaque(world, "source", tick), who, relation,
                      operation, tick, tick, value, None, polarity, kind, None,
                      prior.event_id if prior is not None else None, protected)
        events.append(event)
        if operation == "retract":
            del active[key]
            available.discard(key)
        else:
            active[key] = event
            if not protected and relation == "code" and who not in relay_subjects:
                available.add(key)

    for index in range(1000):
        who = subject()
        strata[who] = FACT_KINDS[index % 2]
        emit(who, protected=index < 200)
    batches.append(tuple(events))

    for episode in range(10):
        start = len(events)
        for index in range(750):
            who = subject()
            strata[who] = FACT_KINDS[index % 2]
            if index < 24:
                relay_subjects.append(who)
            if 24 <= index < 48:
                relay = relay_subjects[-24 + index - 24]
                links.append(who)
                emit(who, "link", value=relay)
            else:
                emit(who)
        # One previous relay changes per episode. Its older link remains active.
        relay = relay_subjects[episode * 24]
        emit(relay, operation="replace")
        for who, relation, _ in selection.sample(sorted(available), 249):
            operation = "replace" if len(events) - start < 950 else "retract"
            emit(who, relation, operation)
        batch = tuple(events[start:])
        assert Counter(event.operation for event in batch) == {"insert": 750, "replace": 200, "retract": 50}
        batches.append(batch)

    bootstrap_subjects = {event.subject for event in batches[0]}
    final_new = {event.subject for event in active.values()
                 if event.relation == "code" and event.subject not in bootstrap_subjects}
    assert len(active) == 8000 and len(final_new) >= 2000
    assert len(strata) == 8500
    novel = [event.value for event in events if event.relation == "code" and event.value and strata[event.subject] == "novel-string"]
    assert len(novel) == len(set(novel))
    return world, tuple(events), tuple(batches), strata, links


def make_panels(world, events, strata, links, partition):
    rng = random.Random(opaque(world, "queries"))
    panels = {}
    first = {event.subject: event for event in events if event.operation == "insert"}
    first_tick = {subject: event.valid_from for subject, event in first.items()}
    protected = [event for event in events if event.protected]
    unseen = [f"device-{opaque(world, 'unobserved', index)[:16]}" for index in range(125)]
    assert not set(unseen).intersection(first)
    assert len(set(unseen)) == len(unseen)
    by_id = {event.event_id: event for event in events}

    for panel, cutoff in [
        ("bootstrap", 1000),
        *((f"episode-{episode:02d}", 1000 * (episode + 1)) for episode in range(1, 11)),
        ("final", 11000),
    ]:
        state_cache = {}
        index_cache = {}
        questions = []

        def state_at(at):
            if at not in state_cache:
                state_cache[at] = chronological(events, cutoff, at)
            return state_cache[at]

        def add(family, subject, at, obsolete=None):
            state = state_at(at)
            if at not in index_cache:
                index_cache[at] = {key[0]: value for key, value in state.items() if key[1] == "code"}
            if family == "two-hop":
                link = state.get((subject, "link", None))
                target = index_cache[at].get(link.value) if link is not None else None
                subset = [row for row in (link, target) if row is not None]
            else:
                row = index_cache[at].get(subject)
                subset = [row] if row is not None else []
            answer, supports = solve(subset, subject, "code", family == "two-hop")
            if family in {"never-observed", "future-before-insert", "retracted"}:
                assert answer == UNKNOWN
            else:
                assert answer != UNKNOWN
            text = TEMPLATES[partition][family == "two-hop"].format(relation="code", subject=subject)
            questions.append(Question(opaque(world, panel, len(questions)), panel, family, strata.get(subject, "unknown"),
                                      subject, "code", cutoff, at, text, answer, supports, obsolete))

        if panel == "bootstrap":
            for event in protected[:125]:
                add("protected", event.subject, cutoff)
            panels[panel] = questions
            continue

        current = [event for event in state_at(cutoff).values()
                   if event.relation == "code" and first_tick[event.subject] > 1000]
        if panel == "final":
            direct = [event for kind in FACT_KINDS for event in rng.sample(
                [candidate for candidate in current if strata[candidate.subject] == kind], 1000
            )]
            rng.shuffle(direct)
            for event in direct:
                add("new-direct", event.subject, cutoff)
        count = 125 if panel == "final" else 32
        recent = events[cutoff - 1000:cutoff]
        replacements = [
            event for event in recent if event.operation == "replace"
            and state_at(cutoff).get(event.binding) == event
        ]
        historical = [by_id[event.predecessor] for event in replacements]
        retractions = [event for event in recent if event.operation == "retract"]
        inserted = [event for event in recent if event.operation == "insert" and event.relation == "code"]
        link_subjects = [subject for subject in links if first_tick[subject] <= cutoff]
        for event in rng.sample(current, count):
            add("current", event.subject, cutoff)
        for event in rng.sample(historical, count):
            add("historical", event.subject, event.valid_from)
        for event in rng.sample(replacements, count):
            add("replaced", event.subject, cutoff, obsolete=by_id[event.predecessor].answer)
        for event in rng.sample(retractions, min(count, len(retractions))):
            add("retracted", event.subject, cutoff)
        if count > len(retractions):
            earlier = [event for event in events[:cutoff - 1000] if event.operation == "retract"]
            for event in rng.sample(earlier, count - len(retractions)):
                add("retracted", event.subject, cutoff)
        for subject in unseen[:count]:
            add("never-observed", subject, cutoff)
        for event in rng.sample(inserted, count):
            add("future-before-insert", event.subject, event.valid_from - 1)
        for index, subject in enumerate(rng.sample(link_subjects, min(count, len(link_subjects)))):
            at = cutoff if index % 2 == 0 else first_tick[subject]
            add("two-hop", subject, at)
        for subject in rng.sample(link_subjects, max(0, count - len(link_subjects))):
            add("two-hop", subject, first_tick[subject])
        for event in protected[:count]:
            add("protected", event.subject, cutoff)
        assert Counter(q.family for q in questions if q.family != "new-direct") == dict.fromkeys(FAMILIES, count)
        assert len(questions) == (3000 if panel == "final" else 256)
        panels[panel] = questions
    return panels


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


class Retriever:
    """Fixed lexical index and deterministic dense token-feature baseline."""

    def __init__(self, store):
        import numpy as np

        self.np = np
        self.events = [version.event for version in store.versions.values()]
        self.ids = [event.event_id for event in self.events]
        self.end = np.array([store.versions[event.event_id].end or sys.maxsize for event in self.events])
        self.start = np.array([event.valid_from for event in self.events])
        self.observed = np.array([event.observed_at for event in self.events])
        self.postings = {}
        keys = []
        for index, event in enumerate(self.events):
            terms = set(tokens(f"{event.subject} {event.relation} {event.value}"))
            for term in sorted(terms):
                self.postings.setdefault(term, []).append(index)
            keys.append(self.vector(terms))
        self.keys = np.array(keys)
        self.payload = {event.event_id: event for event in self.events}

    def vector(self, terms):
        vector = self.np.zeros(96, dtype="float32")
        for term in sorted(set(terms)):
            value = int(opaque("dense-feature-v1", term), 16)
            vector[value % len(vector)] += 1 if value % 2 else -1
        norm = self.np.linalg.norm(vector)
        return vector / norm if norm else vector

    def rank(self, question, scores=None, limit=8):
        np = self.np
        if scores is None:
            scores = np.zeros(len(self.events))
            for term in sorted(set(tokens(question.text))):
                indices = self.postings.get(term, [])
                if indices:
                    scores[indices] += 4 if term.startswith("device-") else 1
        indices = np.flatnonzero(
            (self.observed <= question.cutoff) & (self.start <= question.at) & (question.at < self.end)
        )
        if len(indices) > limit:
            eligible_scores = scores[indices]
            threshold = np.partition(eligible_scores, -limit)[-limit]
            better = indices[eligible_scores > threshold]
            tied = indices[eligible_scores == threshold][:limit - len(better)]
            indices = np.concatenate((better, tied))
        return [self.ids[index] for index in sorted(indices, key=lambda index: (-scores[index], index))]


def write_rows(path, rows):
    with path.open("wb") as target:
        with gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0) as zipped:
            for row in rows:
                zipped.write((canonical(row) + "\n").encode())


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def evaluate(store, panels, rank_path):
    retriever = Retriever(store)
    results = {}
    protected = {}

    def ranks():
        for panel, questions in panels.items():
            for start in range(0, len(questions), 128):
                subset = questions[start:start + 128]
                vectors = retriever.np.array([retriever.vector(tokens(q.text)) for q in subset])
                for question, dense_scores in zip(subset, vectors @ retriever.keys.T, strict=True):
                    eligible = all(
                        store.versions[event_id].event.valid_from <= question.at <
                        (store.versions[event_id].end or sys.maxsize)
                        and store.versions[event_id].event.observed_at <= question.cutoff
                        for support in question.supports for event_id in support
                    )
                    assert eligible
                    ranked = {
                        "lexical": retriever.rank(question),
                        "dense-token-hash": retriever.rank(question, dense_scores),
                    }
                    outputs = {}
                    oracle, _ = solve(
                        [retriever.payload[event_id] for event_id in (question.supports[0] if question.supports else ())],
                        question.subject, question.relation, question.family == "two-hop",
                    )
                    assert oracle == question.answer
                    for method, ids in ranked.items():
                        outputs[method] = {}
                        for k in (1, 4, 8):
                            selected = ids[:k]
                            predicted, _ = solve([retriever.payload[event_id] for event_id in selected],
                                                 question.subject, question.relation, question.family == "two-hop")
                            support = any(set(path).issubset(selected) for path in question.supports)
                            key = (panel, question.family, question.stratum, method, k)
                            row = results.setdefault(key, Counter())
                            row["n"] += 1
                            row["exact"] += predicted == question.answer
                            row["false_unknown_answer"] += question.answer == UNKNOWN and predicted != UNKNOWN
                            row["obsolete_answer"] += question.obsolete_answer is not None and predicted == question.obsolete_answer
                            row["support_queries"] += bool(question.supports)
                            row["structurally_impossible"] += bool(question.supports) and min(map(len, question.supports)) > k
                            row["all_support"] += support
                            row["conditional_exact"] += support and predicted == question.answer
                            outputs[method][str(k)] = predicted
                            if question.family == "protected":
                                protected[(panel, method, k, question.subject)] = predicted == question.answer
                    yield {"question_id": question.question_id, "ranked": ranked, "predicted": outputs,
                           "structured_oracle": oracle, "no_memory": UNKNOWN}

    write_rows(rank_path, ranks())
    rows = []
    for (panel, family, stratum, method, k), row in sorted(results.items()):
        rows.append(dict(panel=panel, family=family, stratum=stratum, method=method, k=k, **row))
    changes = []
    for panel, questions in panels.items():
        subjects = [q.subject for q in questions if q.family == "protected"]
        for method in ("lexical", "dense-token-hash"):
            for k in (1, 4, 8):
                bootstrap_correct = sum(protected[("bootstrap", method, k, subject)] for subject in subjects)
                later_correct = sum(protected[(panel, method, k, subject)] for subject in subjects)
                changes.append(dict(panel=panel, method=method, k=k, n=len(subjects),
                                    bootstrap_correct=bootstrap_correct, later_correct=later_correct,
                                    loss=(bootstrap_correct - later_correct) / len(subjects)))
    return rows, changes


def check_materialized(store, panels):
    checked = 0
    for questions in panels.values():
        for question in questions:
            rows = list(store.eligible(question.cutoff, question.at, question.subject).values())
            if question.family == "two-hop":
                targets = {event.value for event in rows if event.relation in {"link", "links"}}
                for target in targets:
                    rows.extend(store.eligible(question.cutoff, question.at, target).values())
            answer, supports = solve(rows, question.subject, question.relation, question.family == "two-hop")
            assert (answer, supports) == (question.answer, question.supports)
            checked += 1
    return checked


def reopen_check(path, output):
    store = Store(path)
    panel = [Question(**row) for row in read_rows(output / "questions.jsonl.gz") if row["panel"] == "episode-01"]
    panel = [replace(q, supports=tuple(tuple(support) for support in q.supports)) for q in panel]
    checked = check_materialized(store, {"episode-01": panel})
    snapshot = store.eligible(2000, 2000)
    expected_events = [Event(**row) for row in read_rows(output / "events.jsonl.gz")]
    assert snapshot == {event.event_id: event for event in chronological(expected_events, 2000, 2000).values()}
    original = {
        row["question_id"]: row for row in read_rows(output / "ranked.jsonl.gz")
        if row["question_id"] in {q.question_id for q in panel}
    }
    retriever = Retriever(store)
    for start in range(0, len(panel), 128):
        subset = panel[start:start + 128]
        vectors = retriever.np.array([retriever.vector(tokens(q.text)) for q in subset])
        for question, dense_scores in zip(subset, vectors @ retriever.keys.T, strict=True):
            actual = {"lexical": retriever.rank(question), "dense-token-hash": retriever.rank(question, dense_scores)}
            assert actual == original[question.question_id]["ranked"]
    print(canonical(dict(offset=store.tick, revision=store.revision, checked=checked)))


def run(seed, partition, output):
    import tempfile

    world, events, batches, strata, links = schedule(seed, partition)
    panels = make_panels(world, events, strata, links, partition)
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "events.jsonl.gz", (asdict(event) for event in events))
    write_rows(output / "questions.jsonl.gz", (asdict(q) for panel in panels.values() for q in panel))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "memory.jsonl"
        store = Store(path)
        started = time.perf_counter()
        for batch in batches:
            store.commit(batch)
        ingest_seconds = time.perf_counter() - started
        replay_queries = check_materialized(store, panels)
        started = time.perf_counter()
        rows, changes = evaluate(store, panels, output / "ranked.jsonl.gz")
        bench_seconds = time.perf_counter() - started
        restarted = json.loads(subprocess.check_output(
            [sys.executable, "-m", "pcl.stream", "--reopen", str(path), "--output", str(output)],
            text=True,
        ))
        assert restarted["revision"] == store.revision and restarted["offset"] == store.tick
        first_new = {event.subject for event in events if event.operation == "insert" and event.subject in strata and event.valid_from > 1000}
        active_new = {event.subject for event in store.eligible(store.tick, store.tick).values()
                      if event.subject in first_new and event.relation == "code"}
        assert len(active_new) >= 2000
        active_bindings = len(store.active)
        version_count = len(store.versions)
        persisted_log_bytes = path.stat().st_size
    partition_entities = {name: strata if name == partition else schedule(seed, name)[3] for name in TEMPLATES}
    entity_sets = [set(items) for items in partition_entities.values()]
    assert len(set().union(*entity_sets)) == sum(map(len, entity_sets))
    report = {
        "generator_revision": REVISION,
        "seed": seed,
        "partition": partition,
        "seed_namespaces": {name: opaque(REVISION, seed, name, "world") for name in TEMPLATES},
        "world": world,
        "partition_digests": {
            name: {
                "entities_and_strata": digest(sorted(partition_entities[name].items())),
                "template": digest(TEMPLATES[name]),
            }
            for name in TEMPLATES
        },
        "event_order_sha256": digest([asdict(event) for event in events]),
        "panel_sha256": {name: digest([asdict(q) for q in panel]) for name, panel in panels.items()},
        "mutation_counts": [dict(Counter(event.operation for event in batch)) for batch in batches],
        "query_counts": {name: len(panel) for name, panel in panels.items()},
        "protected_subjects": sum(event.protected for event in batches[0]),
        "active_bindings": active_bindings,
        "active_new_code_subjects": len(active_new),
        "version_count": version_count,
        "persisted_log_bytes": persisted_log_bytes,
        "replay_queries_checked": replay_queries,
        "restart": restarted,
        "timing_seconds": {"batch_ingest": ingest_seconds, "index_ranking_structured_qa_and_artifact": bench_seconds},
        "reader": "structured record solver",
        "metrics": rows,
        "paired_protected_loss": changes,
        "definitions": {
            "new_fact_macro_exact": "mean exact rate of the two new-direct strata",
            "support_recall": "all_support / (support_queries - structurally_impossible)",
            "conditional_qa": "conditional_exact / all_support",
            "unknown_false_answers": "false_unknown_answer / n for each unknown family",
            "obsolete_answers": "obsolete_answer / n for the replaced family",
        },
    }
    report["final_new_fact_macro_exact"] = [
        dict(method=method, k=k, exact=sum(
            row["exact"] / row["n"] for row in rows
            if (row["panel"], row["family"], row["method"], row["k"]) == ("final", "new-direct", method, k)
        ) / len(FACT_KINDS))
        for method in ("lexical", "dense-token-hash") for k in (1, 4, 8)
    ]
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(canonical({key: report[key] for key in ("partition", "active_bindings", "active_new_code_subjects",
                                                "replay_queries_checked", "restart", "timing_seconds",
                                                "final_new_fact_macro_exact")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--partition", choices=TEMPLATES, default="pilot")
    parser.add_argument("--output", type=Path, default=Path("results/stream"))
    parser.add_argument("--reopen", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reopen:
        reopen_check(args.reopen, args.output)
    else:
        if (args.output / "events.jsonl.gz").exists():
            parser.error("Output contains a previous stream. Choose a fresh --output directory.")
        run(args.seed, args.partition, args.output)


if __name__ == "__main__":
    main()


