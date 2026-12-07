import gzip
import json
from types import SimpleNamespace

import pytest

from pcl import natural_extractor, stream_v3 as temporal, temporal_checkpoints as ck
from scripts import verify_phase3


def small_world(item):
    return dict(seed=7, item=item, world=str(item), split="test",
                queries=[dict(stratum="two_hop", truth="Amy")])


def fake_rows(worlds):
    for w, noise, kind, k, rho in ck.test_specs(worlds):
        yield dict(seed=w["seed"], item=w["item"], world=w["world"], split=w["split"],
                   noise=noise, noise_kind=kind, k=k, rho=rho, stratum="two_hop", truth="Amy",
                   prediction="Amy", available=True, question="Q", statement="S", answer="Amy",
                   pmi=2, baseline=None)


def test_block_binds_grid_digest_and_lock(tmp_path):
    worlds = [small_world(13), small_world(42)]
    rows = list(fake_rows(worlds))
    path = tmp_path / "test.gz"
    ck.save_block(path, rows, worlds, {"lock": "old"}, 1.0)
    assert ck.load_block(path, worlds, {"lock": "old"}) == rows
    with pytest.raises(ValueError, match="identity"):
        ck.load_block(path, worlds, {"lock": "new"})
    with pytest.raises(ValueError, match="registered"):
        ck.load_block(path, worlds[::-1], {"lock": "old"})
    with pytest.raises(ValueError):
        ck.save_block(path, rows[:-1], worlds, {"lock": "old"}, 1.0)
    assert ck.load_block(path, worlds, {"lock": "old"}) == rows
    raw = gzip.decompress(path.read_bytes()).replace(b'"pmi": 2', b'"pmi": 3')
    path.write_bytes(gzip.compress(raw))
    with pytest.raises(ValueError, match="digest"):
        ck.load_block(path, worlds, {"lock": "old"})


def test_resume_skips_complete_worlds_and_rebuilds_public_logs(tmp_path, monkeypatch):
    out = tmp_path / "phase3"
    out.mkdir()
    (out / "lock_state.json").write_text('{"lock":"test"}')
    monkeypatch.setattr(verify_phase3, "require_stage_zero", lambda _: out)
    monkeypatch.setattr(natural_extractor, "FrozenLanguageModel",
                        lambda _: SimpleNamespace(vector=None))
    monkeypatch.setattr(temporal, "partition", lambda *args: iter([small_world(0)]))
    monkeypatch.setattr(temporal, "relation_schema", lambda w: ())
    monkeypatch.setattr(temporal, "calibrate_links", lambda *args: 0.1)
    fit_calls = []

    def fit(folder, model, cal, schema):
        fit_calls.append(folder)
        for name in ck.PREVIOUS_CAL:
            (folder / name).write_bytes(name.encode())

    monkeypatch.setattr(temporal, "_fit_temporal_calibration", fit)
    monkeypatch.setattr(temporal, "_replay_calibration",
                        lambda _: (None, SimpleNamespace(threshold=lambda: 0.5)))
    monkeypatch.setattr(temporal, "temporal_reports", lambda _: ({"pass": False}, None))

    def blocks(work, seeds, n):
        for i in range(2):
            yield work / f"{i}.gz", [small_world(i)], i

    monkeypatch.setattr(temporal, "_blocks", blocks)
    seen = []

    def score(worlds, model, schema, config, floor, cache):
        item = worlds[0]["item"]
        seen.append(item)
        if seen == [0, 1]:
            raise RuntimeError("interrupted")
        if item == 1:
            assert cache["Q", "S", "Amy"] == 2
        yield from fake_rows(worlds)

    monkeypatch.setattr(temporal, "_test_rows", score)
    with pytest.raises(RuntimeError, match="interrupted"):
        temporal.run(out, device="cpu")
    assert not (out / "temp-v3-paired.jsonl.gz").exists()
    temporal.run(out, device="cpu")
    assert seen == [0, 1, 1]
    assert len(fit_calls) == 1
    expected = list(fake_rows([small_world(0), small_world(1)]))
    for name, k in [("temp-v3-paired.jsonl.gz", 1), ("temp-v3-sensitivity.jsonl.gz", 2)]:
        assert list(temporal._read_log(out / name)) == [r for r in expected if r["k"] == k]
    assert json.loads((out / "temp-v3.json").read_bytes()) == {"pass": False}
    monkeypatch.setattr(natural_extractor, "FrozenLanguageModel",
                        lambda _: pytest.fail("completed blocks must not load a model"))
    temporal.run(out, device="cpu")
    (out / "support-frozen.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed calibration file"):
        temporal.run(out, device="cpu")


def test_clean_cell_uses_canonical_noise_label(monkeypatch):
    monkeypatch.setattr(temporal, "validate_panel", lambda _: None)
    row = next(fake_rows([small_world(0)]))
    assert type(row["noise"]) is int
    assert temporal.primary_summary([row])["omission/0.0/two_hop"]["correct"] == 1
