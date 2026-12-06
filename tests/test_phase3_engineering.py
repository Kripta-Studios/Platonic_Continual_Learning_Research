import gzip
import hashlib
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pcl.hardware import select_microbatch, vram_cap
from pcl.hardware_gate import sparse_loss
from pcl.kv_fallback import SelectedPositions, blend, cache_blocks, restore
from pcl.migration_reader import attribute_rows, eligible_directions
from pcl.protocol import SEEDS, validate_panel
from pcl.reader import Projector, Reader, derange
from pcl.stats import paired_interval
from scripts import (
    acquire_external_v3,
    lock_phase3,
    verify_continual,
    verify_phase2,
    verify_phase3,
    verify_results,
)


def write_json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def write_rows(path, records):
    with gzip.open(path, "wt", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")


def test_hardware_caps_and_sparse_logits():
    assert (
        select_microbatch(
            [dict(batch=4, peak_reserved=8 * 2**30), dict(batch=2, peak_reserved=7 * 2**30)], "qwen"
        )
        == 2
    )
    assert vram_cap("qwen17") == 8 * 2**30
    assert select_microbatch([{"batch": 8, "error": "oom"}], "qwen") is None
    head = torch.nn.Linear(8, 11)
    hidden = torch.randn(3, 5, 8, requires_grad=True)
    labels = torch.arange(15).reshape(3, 5) % 11
    reader = SimpleNamespace(decoder=SimpleNamespace(lm_head=head))
    actual = sparse_loss(reader, hidden, labels, 4)
    reference = torch.nn.functional.cross_entropy(head(hidden).reshape(-1, 11), labels.flatten())
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual, hidden)[0], torch.autograd.grad(reference, hidden)[0]
    )


def test_kv_block_roundtrip_and_blend_cpu():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=48,
        hidden_size=16,
        num_hidden_layers=2,
        intermediate_size=24,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    decoder = Qwen3ForCausalLM(config).eval().requires_grad_(False)
    reader = SimpleNamespace(device="cpu", decoder=decoder)
    prefix = list(range(12))
    with torch.inference_mode():
        native = decoder.model(input_ids=torch.tensor([prefix]), use_cache=True).past_key_values
        blocks, n = cache_blocks(reader, prefix, block=len(prefix))
        assert n == len(prefix)
        layers = [
            SimpleNamespace(
                keys=torch.zeros_like(layer.keys),
                values=torch.zeros_like(layer.values),
                cumulative_length=torch.tensor(0),
            )
            for layer in native.layers
        ]
        engine = SimpleNamespace(reader=reader, cache=SimpleNamespace(layers=layers))
        restore(engine, blocks)
        for actual, expected in zip(layers, native.layers):
            torch.testing.assert_close(actual.keys, expected.keys)
            torch.testing.assert_close(actual.values, expected.values)
            assert actual.cumulative_length == n
        blend(engine, prefix)
        assert torch.isfinite(layers[-1].keys).all()
        before = layers[0].keys.clone()
        patch = SelectedPositions(engine.cache, torch.tensor([2]), n)
        k, v = patch.update(before[:, :, 2:3] * 0, layers[0].values[:, :, 2:3].clone(), 0)
        assert torch.equal(k[:, :, :2], before[:, :, :2]) and not k[:, :, 2].any()


def test_reader_disjoint_panels_projector_and_decoder():
    a, b = attribute_rows("Cal", 256), attribute_rows("Test", 256)
    assert len({r["subject"] for r in a}) == 512
    assert not {r["subject"] for r in a} & {r["subject"] for r in b}
    assert not {r["wording"] for r in a} & {r["wording"] for r in b}
    for family, n in (("materials", 16), ("roles", 24)):
        group = [r for r in b if r["family"] == family and r["wording"] == 4]
        assert len(group) == 256 and len({r["answer"] for r in group}) == n
        for r, i in zip(group, derange(group, random.Random(7))):
            assert all(r[k] != group[i][k] for k in ("pair_id", "subject", "answer"))
    reader = Reader.__new__(Reader)
    reader.decoder = torch.nn.Linear(4, 4).requires_grad_(False)
    projector = Projector(4, 4)
    values = torch.randn(8, 4)
    projector.condition(values, "center-rms")
    projector.requires_grad_(False)
    fingerprint = reader.fingerprint()
    before = {k: p.clone() for k, p in projector.state_dict().items()}
    assert reader.decoder(projector(values)).shape == (8, 8, 4)
    assert reader.fingerprint() == fingerprint and not any(
        p.requires_grad for p in reader.decoder.parameters()
    )
    assert all(torch.equal(before[k], p) for k, p in projector.state_dict().items())
    cells = [
        dict(
            source="mpnet",
            target="minilm",
            corpus=c,
            anchors=300,
            method="zero_prior_ridge",
            metric="csls",
            r1=0.70,
        )
        for c in ("paws", "factual")
    ]
    assert eligible_directions(cells) == [("mpnet", "minilm")]
    cells[1]["r1"] = 0.69
    assert not eligible_directions(cells)


def test_questions_filter_and_qqp_exclusion(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pcl.unpaired_migration import questions

    target = tmp_path / "qqp/validation-examples.parquet"
    target.parent.mkdir()
    pq.write_table(
        pa.table(
            {"question1": ["a b c", "  a b c", "short"], "question2": [None, "too " * 34, "d e f"]}
        ),
        target,
    )
    with pytest.raises(ValueError, match="Phase 3 excludes"):
        questions(target, phase3=True)
    with pytest.raises(ValueError, match="Only 2"):
        questions(target)


@pytest.mark.parametrize(
    "x,y,draws",
    [
        ([1], [1, 2], 2),
        ([[[1]]], [[[0]]], 2),
        ([np.nan], [0], 10),
        ([np.inf], [0], 10),
        ([1], [1], 1),
    ],
)
def test_bad_statistic(x, y, draws):
    with pytest.raises(ValueError):
        paired_interval(x, y, draws=draws)


def test_paired_contrast_and_holm():
    panel = [
        dict(seed=s, stratum="heldout", item=i, contrast="B1", treatment=int(i % 3 == 0), control=0)
        for i in range(256)
        for s in SEEDS
    ]
    data = verify_phase3.audit_contrasts(panel)
    assert data["B1"]["n"] == 256 and data["B1"]["draws"] == 10000
    low, high = data["B1"]["ci95"]
    assert low < 86 / 256 < high and data["B1"]["p_holm"] == 2 * data["B1"]["p"]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_panel(panel + [panel[0]])
    with pytest.raises(ValueError):
        validate_panel(panel[1:])
    assert verify_phase3.exact("  STRASSE", "Straße") == (False, True)


def test_lock_determinism_dirty_tree_and_tamper(tmp_path, monkeypatch):
    from subprocess import run

    for d in ("docs", "pcl", "scripts", "tests"):
        (tmp_path / d).mkdir()
    for doc in (lock_phase3.ROOT / "docs").glob("*FASE3*.md"):
        (tmp_path / "docs" / doc.name).write_bytes(doc.read_bytes())
    (tmp_path / "requirements-study.txt").touch()
    code = tmp_path / "pcl/sample.py"
    code.write_text("x = 1")
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=test", "-c", "user.email=t@localhost", "commit", "-qm", "fixture"],
    ):
        run(["git", *args], cwd=tmp_path, check=True)
    out = tmp_path / "results/phase3"
    state = lock_phase3.lock(out, root=tmp_path)
    assert lock_phase3.lock(out, root=tmp_path) == state
    assert lock_phase3.sha(out / "pre_run_source.zip") == state["pre_run_source_sha256"]
    code.write_text("x = 2")
    with pytest.raises(ValueError, match="Dirty source"):
        lock_phase3.lock(out, root=tmp_path)
    (out / "pre_run_source.zip").write_bytes(b"corrupt")
    code.write_text("x = 1")
    with pytest.raises(ValueError, match="archive differs"):
        lock_phase3.lock(out, root=tmp_path)


def test_historical_scripts_on_temporary_archive(tmp_path, monkeypatch):
    sys_path = str(lock_phase3.ROOT / "scripts")
    monkeypatch.syspath_prepend(sys_path)
    from scripts import lock_phase2

    folder = tmp_path / "results/phase2"
    folder.mkdir(parents=True)
    artifact = folder.parent / "prior.txt"
    artifact.write_bytes(b"prior")
    ledger = folder.parent / "SHA256SUMS"
    ledger.write_text(hashlib.sha256(b"prior").hexdigest() + "  results/prior.txt\n")
    for k, obj in {
        "hardware-gate": {"pass": False},
        "kv": {"gate": True},
        "migration-whitened": {},
        "migration-legacy": {},
        "unpaired": {},
    }.items():
        write_json(folder / (k + ".json"), obj)
    monkeypatch.setattr(lock_phase2, "ROOT", tmp_path)
    monkeypatch.setattr(lock_phase2, "FOLDER", folder)
    monkeypatch.setattr(lock_phase2, "verify", lambda _: dict(hardware_latency_pass=False))
    monkeypatch.setattr(lock_phase2.subprocess, "check_output", lambda *a, **kw: "fixture")
    for p in (
        "requirements-study.txt",
        "docs/PHASE2_RESEARCH_COUNCIL.md",
        "docs/PHASE2_BINDING_PROTOCOL.md",
        "docs/PHASE2_EXECUTION_ES.md",
    ):
        path = tmp_path / p
        path.parent.mkdir(exist_ok=True)
        path.touch()
    lock_phase2.main()
    assert json.loads((folder / "audit.json").read_bytes())["kv_gate"] is True
    monkeypatch.setattr(verify_results, "__file__", str(tmp_path / "scripts/verify_results.py"))
    verify_results.main()
    artifact.write_bytes(b"bad")
    with pytest.raises(SystemExit):
        verify_results.main()


def test_phase2_migration_verifier_uses_rows(tmp_path):
    key = dict(source="a", target="b", anchors=5, method="ridge", metric="cosine")
    write_json(
        tmp_path / "migration.json",
        dict(
            store_size=10000,
            bm25_r10=0.1,
            cells=[dict(**key, r5=1.0, native_r5=1.0, post_write_r5=1.0)],
        ),
    )
    row = dict(**key, ids=list(range(768)), hits=[1] * 768, native=[1] * 768)
    path = tmp_path / "migration-paired.jsonl.gz"
    write_rows(path, [dict(row, seed=s) for s in SEEDS])
    assert len(verify_phase2.verify_migration(tmp_path, "migration")) == 1
    write_rows(path, [dict(row, seed=7)] * 3)
    with pytest.raises(AssertionError):
        verify_phase2.verify_migration(tmp_path, "migration")


def test_verify_continual_reconstructs_events(tmp_path, monkeypatch):
    monkeypatch.setattr(verify_continual, "ROOT", tmp_path)
    for study in ("frozen_stream", "trained_replay", "slot_stream"):
        folder = tmp_path / study
        folder.mkdir()
        n = 320 if study == "slot_stream" else 640
        predictions = [dict(id=i, answer="new", completion="new ", correct=True) for i in range(n)]
        write_rows(folder / "predictions.jsonl.gz", predictions)
        write_json(
            folder / "report.json",
            {"counts": {"all" if n == 320 else "all/all": {"n": n, "correct": n}}},
        )
    folder = tmp_path / "frozen_stream"
    write_rows(
        folder / "questions.jsonl.gz",
        [dict(id=i, subject="x", field="r", cutoff=2, at=1, answer="new") for i in range(640)],
    )
    write_rows(folder / "ranked.jsonl.gz", [dict(id=i, accepted_id=2) for i in range(640)])
    write_rows(
        folder / "events.jsonl.gz",
        [
            dict(
                subject="x",
                relation="r",
                observed_at=2,
                valid_from=1,
                operation="assert",
                value="new",
                event_id=2,
            )
        ],
    )
    verify_continual.main()


def test_acquisition_is_closed_offline(tmp_path):
    with pytest.raises(ValueError, match="online session"):
        acquire_external_v3.acquire(tmp_path / "external_manifest.json")


@pytest.mark.parametrize("replay_ok,paws_ok", [(True, True), (False, True), (True, False)])
def test_diag_data_gate_is_independent_of_whitening(tmp_path, monkeypatch, replay_ok, paws_ok):
    from pcl import migration_data, phase2_geometry

    reference = dict(source="a", target="b", method="ridge", anchors=5, metric="csls",
                     r5=1.0, post_write_r5=1.0)
    cells = [dict(reference, r5=float(replay_ok))]
    parity = dict(reference="results/phase2/migration.json", values_checked=2,
                  identical=1 + int(replay_ok), max_absolute_error=float(not replay_ok),
                  passed=replay_ok)
    historical = tmp_path / "results/phase2"
    historical.mkdir(parents=True)
    write_json(historical / "migration.json", {"cells": [reference]})
    write_json(tmp_path / "diag-migration-replay.json", dict(parity, cells=cells))
    jepa = dict(rank=58, variance_ratio=2.1520, passed=False)
    paws = {"passed": paws_ok}
    write_json(tmp_path / "diag-jepa.json", jepa)
    write_json(tmp_path / "paws-audit.json", paws)
    monkeypatch.setattr(verify_phase3, "ROOT", tmp_path)
    monkeypatch.setattr(phase2_geometry, "cpu_diag", lambda *args: jepa)
    monkeypatch.setattr(migration_data, "paws_audit", lambda: paws)
    diag = verify_phase3.verify_diag(tmp_path)
    assert diag["jepa"]["passed"] is diag["jepa_whitening_pass"] is False
    assert diag["data_pass"] is (replay_ok and paws_ok)


@pytest.mark.parametrize("qcam", [None, "qcam-v2.json", "qcam-longstream.json"])
def test_reader_outcome_03_only_blocks_qcam(tmp_path, monkeypatch, qcam, thermal_report):
    from pcl import stream_v3
    from scripts import verify_phase3_migration

    source = b"fixture"
    (tmp_path / "pre_run_source.zip").write_bytes(source)
    write_json(tmp_path / "lock_state.json", dict(exploratory=False, protocol_sha256="p",
               pre_run_source_sha256=hashlib.sha256(source).hexdigest()))
    monkeypatch.setattr(lock_phase3, "snapshot", lambda _: (source, "p"))
    monkeypatch.setattr(verify_phase3, "verify_diag", lambda *a, **kw: {"data_pass": True})
    write_json(tmp_path / "sys0-breakeven.json", thermal_report)
    monkeypatch.setattr(verify_phase3, "verify_reader0", lambda *a: {"target_decoder": None})
    if qcam:
        (tmp_path / qcam).touch()
        with pytest.raises(ValueError, match="Q-CAM"):
            verify_phase3.verify(tmp_path)
        return
    monkeypatch.setattr(verify_phase3_migration, "verify_migration", lambda _: True)
    monkeypatch.setattr(stream_v3, "verify_temporal",
                        lambda _: {"G-TEMP-v3": True, "G-EXTRACT-v3": True})
    (tmp_path / "external_manifest.json").touch()
    monkeypatch.setattr(verify_phase3, "audit_contrasts", lambda _: {"E1": {}})
    report = verify_phase3.verify(tmp_path)
    assert report["G-SYS-0"] is False
    assert report["G-SYS-0-integrity"] is True
    assert report["G-READER-0"]["target_decoder"] is None
    assert report["G-MIG-v3"] and report["G-TEMP-v3"] and report["G-EXT-v3"] == {"E1": {}}


def test_finalize_extends_only_temporary_ledger(tmp_path, monkeypatch):
    folder = tmp_path / "results/phase3"
    ledger = folder.parent / "SHA256SUMS"
    folder.mkdir(parents=True)
    artifact = folder.parent / "historical.bin"
    artifact.write_bytes(b"fixture")
    historical = [f"{lock_phase3.sha(artifact)}  results/historical.bin"]
    ledger.write_text(historical[0] + "\n")
    monkeypatch.setattr(lock_phase3, "snapshot", lambda _: (b"source", "protocol"))
    monkeypatch.setattr(lock_phase3, "git", lambda _, op, *args: "" if op == "status" else "test")
    monkeypatch.setattr(lock_phase3, "check_history", lambda _: historical)
    monkeypatch.setattr(verify_phase3, "verify", lambda _: {"used_checkpoints": [], "stop": "3.0A"})
    lock_phase3.lock(folder, root=tmp_path)
    report = lock_phase3.lock(folder, finalize=True, root=tmp_path)
    assert report["pre_run_source_sha256"] == report["post_run_source_sha256"]
    assert ledger.read_text().splitlines()[0] == historical[0]
    for line in ledger.read_text().splitlines():
        digest, relative = line.split("  ", 1)
        assert lock_phase3.sha(tmp_path / relative) == digest
    old_ledger = ledger.read_bytes()
    monkeypatch.setattr(lock_phase3, "snapshot", lambda _: (b"other", "protocol"))
    with pytest.raises(ValueError, match="differs"):
        lock_phase3.lock(folder, finalize=True, root=tmp_path)
    assert ledger.read_bytes() == old_ledger


@pytest.fixture
def system_report():
    from pcl.breakeven import CELLS, run_trials

    models = {}
    for model in ("qwen", "qwen17"):
        cells = []
        for seed, (batch, length, output) in enumerate(CELLS):
            oracle_e2e = 1.0 if (batch, length, output) == (4, 2048, 4) else 1.5
            samples = dict(text=(1.0, 0.1, 2.0), oracle=(0.5, 0.05, oracle_e2e))
            result = run_trials(str, samples.__getitem__, lambda: None, dict, 30, seed)
            cells.append(
                dict(
                    batch=batch,
                    length=length,
                    output=output,
                    **result,
                    peak_reserved_bytes=128,
                )
            )
        models[model] = dict(
            cells=cells, ghw_pass=True, graph_eager_parity_token_ids=list(range(12))
        )
    return {"models": models, "pass": True}


@pytest.fixture
def thermal_report(system_report):
    from pcl.breakeven import summarize

    for cell in system_report["models"]["qwen17"]["cells"]:
        if cell["batch"] != 1:
            continue
        for row in cell["trials"][20:]:
            row["samples"]["text"] = (1.0, 0.1, 2.4)
        stats = summarize([row["samples"]["text"] for row in cell["trials"]])
        cell["stats"]["text"] = stats
        cell.update(thermal_parity_pass=False, cooldown=True, passes=False,
                    p95_ratio=cell["stats"]["oracle"]["p95"][2] / stats["p95"][2])
    system_report["pass"] = False
    return system_report


def test_system_rescores_raw_trials(system_report):
    assert verify_phase3.check_system(system_report)
    assert verify_phase3.check_system_integrity(system_report)
    system_report["models"]["qwen"]["cells"][0]["p95_ratio"] = 0.1
    with pytest.raises(ValueError, match="eligibility"):
        verify_phase3.check_system_integrity(system_report)


def test_thermal_drift_preserves_accuracy_admission(tmp_path, monkeypatch, thermal_report):
    from pcl import breakeven

    assert verify_phase3.check_system(thermal_report) is False
    assert verify_phase3.check_system_integrity(thermal_report) is True
    (tmp_path / "lock_state.json").touch()
    write_json(tmp_path / "sys0-breakeven.json", thermal_report)
    monkeypatch.setattr(breakeven, "require_engineering_gate", lambda _: None)
    monkeypatch.setattr(verify_phase3, "verify_reader0", lambda *_: {})
    assert verify_phase3.require_stage_zero(tmp_path) == tmp_path
    thermal_report["pass"] = True
    with pytest.raises(ValueError, match="G-SYS-0"):
        verify_phase3.check_system(thermal_report)
    with pytest.raises(ValueError, match="G-SYS-0"):
        verify_phase3.check_system_integrity(thermal_report)


def test_integrity_requires_safe_vram_in_every_cell(thermal_report):
    cell = next(c for c in thermal_report["models"]["qwen17"]["cells"] if c["batch"] == 1)
    cell["peak_reserved_bytes"] = vram_cap("qwen17") + 1
    assert verify_phase3.check_system_integrity(thermal_report) is False


def test_reader_and_qcam_accuracy_runners_accept_integrity(tmp_path, monkeypatch, thermal_report):
    import sys
    from pcl import breakeven, qcam_v2, reader_gate

    write_json(tmp_path / "sys0-breakeven.json", thermal_report)
    monkeypatch.setattr(breakeven, "require_engineering_gate", lambda _: None)
    monkeypatch.setattr(verify_phase3, "verify_reader0", lambda *_: {})
    summary = dict(target_decoder="qwen17", target_decoder_ghw_pass=True, cells=[
        dict(decoder="qwen17", dataset="binding", arm="text", thinking=False, accuracy=0.8)
    ])
    out = tmp_path / "reader0-ep31.json"
    write_json(out, summary)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (2**32, 2**33))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: None)
    qcam_v2.admit(tmp_path, "qwen17", ep33=False)

    class ReaderAdmitted(Exception):
        pass

    def reach_reader(device, decoder):
        raise ReaderAdmitted(decoder)

    monkeypatch.setattr(reader_gate, "Reader", reach_reader)
    monkeypatch.setattr(sys, "argv", ["reader", "--gate-0b", "--out", str(out)])
    with pytest.raises(ReaderAdmitted, match="qwen"):
        reader_gate.main()


@pytest.mark.parametrize("decoder", ["qwen", "qwen17"])
def test_latency_uses_only_eligible_longstream_cells(thermal_report, decoder):
    from pcl.qcam_v2 import longstream_batches

    assert tuple(longstream_batches(thermal_report, decoder)) == (4,)
    for cell in thermal_report["models"][decoder]["cells"]:
        cell["passes"] = cell["length"] != 2048 or cell["output"] != 4
    with pytest.raises(ValueError):
        longstream_batches(thermal_report, decoder)


def test_integrity_requires_eligible_cell_for_each_model(system_report):
    model = system_report["models"]["qwen17"]
    cell = next(c for c in model["cells"] if c["passes"])
    slower = next(c for c in model["cells"] if not c["passes"])
    for field in ("trials", "blocks", "stats", "passes", "p95_ratio"):
        cell[field] = slower[field]
    model["ghw_pass"] = False
    assert verify_phase3.check_system(system_report) is True
    assert verify_phase3.check_system_integrity(system_report) is False


@pytest.mark.parametrize("damage", ["parity", "order", "trace"])
def test_integrity_verifies_evidence_in_ineligible_cells(thermal_report, damage):
    model = thermal_report["models"]["qwen17"]
    cell = next(c for c in model["cells"] if c["batch"] == 1)
    if damage == "parity":
        model["graph_eager_parity_token_ids"].pop()
    elif damage == "order":
        for row in cell["trials"]:
            row["order"] = ["oracle", "text"]
    else:
        cell["trials"][0]["samples"]["text"] = (0, 0, 0)
    with pytest.raises(ValueError):
        verify_phase3.check_system_integrity(thermal_report)


def test_temporal_failure_skips_model_loading(tmp_path, monkeypatch):
    from pcl import natural_extractor, stream_v3

    monkeypatch.setattr(verify_phase3, "require_stage_zero", lambda _: tmp_path)
    monkeypatch.setattr(stream_v3, "temporal_reports", lambda path: ({"pass": False}, None))
    write_json(tmp_path / "temp-v3.json", {"pass": False})
    natural_extractor.run_from_stream(tmp_path / "absent-stream.gz", tmp_path, "cpu")
    assert stream_v3.verify_temporal(tmp_path) == {"G-TEMP-v3": False, "G-EXTRACT-v3": False}
