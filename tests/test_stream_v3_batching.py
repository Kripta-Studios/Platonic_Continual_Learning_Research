from io import StringIO
import json

import numpy as np

from pcl import stream_v3


def test_panel_batches_preserve_world_order_grounding_and_pmi(monkeypatch):
    class Model:
        reader = None
        link_threshold = 1.0

        def __init__(self):
            self.prepared = set()

        def precache_ground(self, pairs, batch_size):
            assert batch_size == 32
            self.prepared.update(pairs)

        def vector(self, text):
            return np.array([1.0, 0.0])

        def ground(self, claim, turn):
            assert (claim, turn) in self.prepared
            return len(claim) / len(turn)

    calls = []

    def pmi(reader, rows, batch_size):
        assert batch_size == 32
        calls.append(len(rows))
        return [len(r["statement"]) - len(r["answer"]) for r in rows]

    monkeypatch.setattr(stream_v3, "contextual_pmi", pmi)
    worlds = [dict(stream_v3.world(i), seed=7) for i in range(3)]
    specs = [
        (worlds[0], 0.1, "omission", 1, 0),
        (worlds[1], 0.25, "misbinding", 1, 0),
        (worlds[2], 0.25, "omission", 2, 0.5),
    ]
    schema = {"visit"}, {"collaborates"}
    model = Model()
    rows = list(stream_v3._panel_rows(specs, model, schema, threshold=0.0))
    assert len(calls) == 1
    expected = []
    for w, probability, kind, k, rho in specs:
        expected.extend(
            stream_v3.evaluate_world(w, model, schema, probability, kind, 0.0, k, rho)
        )
    assert rows == expected


def test_extract_pmi_cache_preserves_numeric_answer_and_threshold(monkeypatch):
    seen = []

    def pmi(reader, rows, batch_size):
        seen.extend(r["answer"] for r in rows)
        return [float(r["answer"]) for r in rows]

    monkeypatch.setattr(stream_v3, "contextual_pmi", pmi)
    cache, output = {}, StringIO()
    for seed in (7, 17):
        pending = []
        for answer in (None, 1, 2):
            candidate = (
                None
                if answer is None
                else dict(
                    available=True,
                    question="How many?",
                    statement="source",
                    answer=answer,
                )
            )
            pending.append((dict(seed=seed, prediction=None), candidate))
        stream_v3._write_extraction_rows(pending, None, cache, 2.0, output)
        assert not pending
    assert seen == ["1", "2"]
    assert [
        json.loads(line)["prediction"] for line in output.getvalue().splitlines()
    ] == [
        None,
        None,
        2,
        None,
        None,
        2,
    ]
