"""Persistent CPU vector payloads; temporal eligibility is determined by the event store."""
import sqlite3

import torch


class LatentStore:
    """Immutable writes under (encoder version, event ID); read returns vectors in caller order."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA foreign_keys=ON")
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS encoders (
                version TEXT PRIMARY KEY, width INTEGER NOT NULL CHECK(width > 0))""")
            self.db.execute("""CREATE TABLE IF NOT EXISTS vectors (
                version TEXT REFERENCES encoders(version), event TEXT NOT NULL, payload BLOB NOT NULL,
                PRIMARY KEY(version,event))""")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def write(self, version, events, vectors):
        with self.db:
            self._write(version, events, vectors)

    def _write(self, version, events, vectors):
        # The caller owns the transaction.
        if not version or vectors.ndim != 2 or vectors.size(1) < 1:
            raise ValueError("A version and a matrix of vectors are required")
        if len(events) != len(vectors) or any(not event for event in events):
            raise ValueError("Every vector needs an event ID")
        vectors = vectors.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if not torch.isfinite(vectors).all():
            raise ValueError("Nonfinite latent vector")
        self.db.execute("INSERT OR IGNORE INTO encoders VALUES (?,?)", (version, vectors.size(1)))
        width, = self.db.execute("SELECT width FROM encoders WHERE version=?", (version,)).fetchone()
        if width != vectors.size(1):
            raise ValueError("Encoder version already registered with different width")
        for event, vector in zip(events, vectors):
            raw = vector.view(torch.uint8).numpy().tobytes()
            cursor = self.db.execute("INSERT OR IGNORE INTO vectors VALUES (?,?,?)", (version, event, raw))
            if cursor.rowcount == 0:
                old, = self.db.execute("SELECT payload FROM vectors WHERE version=? AND event=?",
                                       (version, event)).fetchone()
                if raw != old:
                    raise ValueError(f"Different payload already stored for {event}")

    def read(self, version, events):
        row = self.db.execute("SELECT width FROM encoders WHERE version=?", (version,)).fetchone()
        if row is None:
            raise KeyError(version)
        values = []
        for event in events:
            record = self.db.execute("SELECT payload FROM vectors WHERE version=? AND event=?",
                                     (version, event)).fetchone()
            if record is None:
                raise KeyError((version, event))
            values.append(torch.frombuffer(bytearray(record[0]), dtype=torch.bfloat16))
        return torch.stack(values) if values else torch.empty((0, row[0]), dtype=torch.bfloat16)


class MemoryStore(LatentStore):
    """Append-only exact-key memory with vectors and events in one database."""

    def __init__(self, path):
        super().__init__(path)
        try:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS memory_events (
                    tick INTEGER PRIMARY KEY,
                    subject TEXT NOT NULL,
                    field TEXT NOT NULL,
                    evidence TEXT,
                    version TEXT REFERENCES encoders(version),
                    CHECK((evidence IS NULL) = (version IS NULL))
                );
                CREATE INDEX IF NOT EXISTS memory_key_clock
                    ON memory_events(subject, field, tick DESC);
            """)
        except sqlite3.Error:
            self.db.close()
            raise

    def latest(self, subject, field, as_of=2**63 - 1):
        return self.db.execute("""
            SELECT tick, version FROM memory_events
            WHERE subject = ? AND field = ? AND tick <= ?
            ORDER BY tick DESC LIMIT 1
        """, (subject, field, as_of)).fetchone()

    def append(self, subject, field, evidence=None, version=None, vectors=None):
        # Serialize the active-key check, tick allocation and all writes.
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if evidence is None:
                latest = self.latest(subject, field)
                if latest is None or latest[1] is None:
                    return None
            tick, = self.db.execute("SELECT COALESCE(MAX(tick), 0) + 1 FROM memory_events").fetchone()
            if evidence is not None:
                self._write(version, [str(tick)], vectors)
            self.db.execute("""
                INSERT INTO memory_events(tick, subject, field, evidence, version)
                VALUES (?, ?, ?, ?, ?)
            """, (tick, subject, field, evidence, version))
        return tick
