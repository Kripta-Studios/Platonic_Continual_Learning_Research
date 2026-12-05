from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from pcl.latent_store import MemoryStore
from pcl.memory_cli import MAX_TICK, WIDTH, PublishedModels, run


class FakeModels:
    version = "memory-cli/e2/test"

    def __init__(self, _arm, _e2, _device):
        pass

    def encode(self, evidence):
        return torch.full((1, WIDTH), {"blue.": 1, "green.": 2, "0042.": 3}[evidence.split()[-1]])

    def generate(self, question, vectors):
        return {"completion": f"{question} / {int(vectors[0, 0])}", "truncated": False}


class MemoryCliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def invoke(self, command, field="color", subject="DEMO01", **kwargs):
        args = Namespace(command=command, db=self.path / "memory.sqlite", subject=subject, field=field,
                         arm="mpnet", e2=Path("unused"), device="cpu", as_of=kwargs.pop("as_of", MAX_TICK),
                         **kwargs)
        return run(args, FakeModels)

    def test_exact_key_history_and_retraction(self):
        original = "The color of unit DEMO01 is blue."
        self.assertEqual(self.invoke("write", evidence=original), {"status": "written", "tick": 1})
        self.assertEqual(self.invoke("write", "access code", evidence="The access code of unit DEMO01 is 0042."),
                         {"status": "written", "tick": 2})
        self.assertEqual(self.invoke("write", evidence="The color of unit DEMO01 is green.")["tick"], 3)
        self.assertEqual(self.invoke("ask"), {
            "status": "unverified", "tick": 3, "completion": "Which color is recorded for unit DEMO01? / 2",
            "truncated": False,
        })
        self.assertTrue(self.invoke("ask", as_of=2)["completion"].endswith("/ 1"))
        self.assertTrue(self.invoke("ask", "access code")["completion"].endswith("/ 3"))
        self.assertEqual(self.invoke("ask", subject="demo01"), {"status": "no_active_record"})
        self.assertEqual(self.invoke("retract"), {"status": "retracted", "tick": 4})
        self.assertEqual(self.invoke("retract"), {"status": "no_active_record"})
        self.assertEqual(self.invoke("ask", as_of=4), {"status": "no_active_record"})
        self.assertEqual(self.invoke("ask", as_of=0), {"status": "no_active_record"})
        self.assertEqual(self.invoke("ask", as_of=3)["tick"], 3)
        self.assertEqual(self.invoke("ask", "access code")["tick"], 2)
        self.assertEqual(self.invoke("write", evidence=original)["tick"], 5)
        with MemoryStore(self.path / "memory.sqlite") as db:
            self.assertEqual(db.db.execute("SELECT evidence FROM memory_events WHERE tick=1").fetchone(),
                             (original,))
            self.assertEqual(db.db.execute("SELECT length(payload) FROM vectors WHERE event='1'").fetchone(),
                             (WIDTH * 2,))

    def test_invalid_key_or_evidence(self):
        with self.assertRaisesRegex(ValueError, "Subject"):
            self.invoke("write", subject="x?", evidence="unused")
        with self.assertRaisesRegex(ValueError, "Expected evidence"):
            self.invoke("write", evidence="The color of unit OTHER is blue.")
        with self.assertRaisesRegex(ValueError, "Expected evidence"):
            self.invoke("write", "access code", evidence="The access code of unit DEMO01 is 42.")

    def test_atomic_failure_and_concurrent_clock(self):
        path = self.path / "memory.sqlite"
        with MemoryStore(path) as db:
            db.db.execute("""
                CREATE TRIGGER reject_event BEFORE INSERT ON memory_events
                WHEN NEW.subject = 'reject'
                BEGIN SELECT RAISE(ABORT, 'rejected event'); END
            """)
            with self.assertRaises(sqlite3.IntegrityError):
                db.append("reject", "color", "evidence", "model", torch.ones(1, WIDTH))
            self.assertEqual(db.db.execute("SELECT COUNT(*) FROM vectors").fetchone(), (0,))
            self.assertEqual(db.db.execute("SELECT COUNT(*) FROM encoders").fetchone(), (0,))

        def write(_):
            with MemoryStore(path) as db:
                return db.append("same", "color", "evidence", "model", torch.ones(1, WIDTH))

        with ThreadPoolExecutor(max_workers=4) as threads:
            self.assertEqual(sorted(threads.map(write, range(12))), list(range(1, 13)))

    def test_published_models_calls_reader_with_question_only(self):
        models = PublishedModels.__new__(PublishedModels)
        models.decoder, models.device, models.weights = "qwen", "cpu", self.path / "fake.pt"
        models.verify_checkpoint = lambda *_: None
        bfloat = torch.ones(1, WIDTH, dtype=torch.bfloat16)
        with patch("pcl.reader.Reader") as reader, patch("pcl.reader.Projector") as projector:
            reader.return_value.generate.return_value = [{"completion": "blue", "truncated": False}]
            self.assertEqual(models.generate("Which color is recorded for unit DEMO01?", bfloat)["completion"],
                             "blue")
            rows, condition, used_projector, vectors = reader.return_value.generate.call_args.args
            self.assertEqual(rows, [{"question": "Which color is recorded for unit DEMO01?"}])
            self.assertEqual(condition, "latent")
            self.assertIs(used_projector, projector.return_value.to.return_value)
            torch.testing.assert_close(vectors, bfloat.float())

    def test_checkpoint_copy_must_match_known_file_digests(self):
        models = PublishedModels.__new__(PublishedModels)
        models.e2 = self.path
        expected = {"revision": "official", "release": "test", "subdirectory": "", "config_sha256": "config"}
        models.checkpoints = {"mpnet": expected}
        files = {"model.safetensors": "original", "tokenizer.json": "tokenizer"}
        (self.path / "checkpoint-files.json").write_text(json.dumps({"mpnet": files}), encoding="utf-8")
        actual = {**expected, "revision": None, "local_files_sha256": files.copy()}
        models.verify_checkpoint("mpnet", lambda _: actual)
        actual["local_files_sha256"]["pytorch_model.bin"] = "competing"
        with self.assertRaisesRegex(ValueError, "extra weight files"):
            models.verify_checkpoint("mpnet", lambda _: actual)
        del actual["local_files_sha256"]["pytorch_model.bin"]
        actual["local_files_sha256"]["model.safetensors"] = "modified"
        with self.assertRaisesRegex(ValueError, "files differ"):
            models.verify_checkpoint("mpnet", lambda _: actual)
        models.checkpoints["mpnet"] = {**actual, "local_files_sha256": files}
        with self.assertRaisesRegex(ValueError, "files differ"):
            models.verify_checkpoint("mpnet", lambda _: actual)
        actual["local_files_sha256"] = files.copy()
        models.verify_checkpoint("mpnet", lambda _: actual)
