"""CPU contract tests for compressed memory, counterfactual donors and benchmark timing."""

import gc
import random
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from pcl import breakeven, qcam
from pcl.binding_data import examples
from pcl.qcam_v2 import (
    QCAMv2,
    contextual,
    global_pe,
    lr_at,
    pack_states,
    unpack_states,
    windows,
)
from pcl.reader import Projector, Reader, derange
from pcl.reader_gate import (
    failure_category,
    reader_choice,
    score_answer,
    selective_text,
)


@pytest.mark.parametrize(
    "factor,cools,passes",
    [(1.05, False, True), (1.12, True, True), (1.22, True, False)],
)
def test_single_live_cache_and_thermal_gate(factor, cools, passes):
    refs, arms, calls, charged = [], [], [], []
    measured = {"text": 0, "oracle": 0}

    class Engine:
        pass

    def build(arm):
        assert all(r() is None for r in refs)
        engine = Engine()
        engine.arm = arm
        arms.append(arm)
        calls.append(0)
        refs.append(weakref.ref(engine))
        return engine

    def measure(engine):
        calls[-1] += 1
        if calls[-1] <= 5:
            return None
        i = measured[engine.arm]
        measured[engine.arm] += 1
        e2e = (1 if engine.arm == "oracle" else 4) * (factor if i >= 20 else 1)
        return [e2e / 4, e2e / 4, e2e]

    released = []

    def release():
        assert refs[-1]() is None
        released.append(len(refs))

    report = breakeven.run_trials(build, measure, release, lambda: {"calls": calls[-1]},
                                  30, 7, budget=SimpleNamespace(advance=charged.append))
    assert len(set(breakeven.CELLS)) == 6
    assert released == [1, 2, 3] and arms[0] == arms[2] != arms[1]
    assert calls == [20, 35, 20] and sum(charged) == 30
    assert [b["calls"] for b in report["blocks"]] == calls
    assert [r["order"] for r in report["trials"]] == [arms[:2]] * 15 + [arms[1:]] * 15
    assert report["thermal_parity_pass"] is passes
    assert report["cooldown"] is cools
    assert report["p95_ratio"] == pytest.approx(0.25)
    assert report["stats"]["text"]["p95"] == pytest.approx([factor, factor, 4 * factor])
    with pytest.raises(ValueError):
        breakeven.run_trials(build, measure, gc.collect, dict, 29, 7)


@pytest.mark.parametrize("name", ["qwen", "qwen17"])
def test_verify_graph_parity_and_position_lifetime(monkeypatch, name):
    class Cache:
        def __init__(self, config, max_cache_len):
            self.length = torch.tensor(0)

        def reset(self):
            self.length.zero_()

        def get_seq_length(self):
            return self.length

    class Decoder:
        config = SimpleNamespace(name=name)

        def __call__(self, input_ids, past_key_values, **kwargs):
            past_key_values.length += input_ids.shape[1]
            logits = torch.zeros((*input_ids.shape, 3))
            logits[:, :, 2] = 1
            return SimpleNamespace(logits=logits)

        def generate(self, input_ids, **kwargs):
            return torch.cat([input_ids, torch.full((1, 12), 2)], dim=1)

    reader = SimpleNamespace(
        decoder=Decoder(),
        tokenizer=SimpleNamespace(encode=lambda *a, **kw: [1] * 128),
        pad=0,
        device="cpu",
    )
    monkeypatch.setattr(breakeven, "StaticCache", Cache)
    monkeypatch.setattr(
        torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=lambda: None)
    )
    monkeypatch.setattr(torch.cuda, "graph", lambda _: nullcontext())
    engine = breakeven.DecodeGraph(reader, torch.zeros((1, 16), dtype=torch.long))
    assert engine.positions.tolist() == list(range(80))
    assert breakeven.verify_graph(reader) == [2] * 12


@pytest.mark.parametrize(
    "raw,answer,exact",
    [
        (" White ", "white", False),
        ("Purple", "purple", False),
        (" white ", "white", True),
    ],
)
def test_qcam_casefold_and_raw(raw, answer, exact):
    reader = SimpleNamespace(generate=lambda *a, **kw: [{"completion": raw}])
    (row,) = qcam.predict(None, reader, {}, [dict(answer=answer, item=1)], "text")
    assert row["correct"] and row["correct_casefold"]
    assert row["correct_raw"] is exact


@pytest.mark.parametrize("n", range(2, 33))
def test_deranged_batches(n):
    rows = [
        dict(
            pair_id=i // 2 if n >= 4 else i,
            subject=i // 2 if n >= 4 else i,
            answer=i % 2 if n % 2 == 0 else i,
        )
        for i in range(n)
    ]
    donors = derange(rows, random.Random(7))
    assert sorted(donors) == list(range(n))
    for i, j in enumerate(donors):
        assert all(rows[i][k] != rows[j][k] for k in ("pair_id", "subject", "answer"))


def test_deranged_across_minibatch_boundary(monkeypatch):
    rows = examples("test", 9, 7)
    index = {id(r): i for i, r in enumerate(rows)}
    monkeypatch.setattr(
        qcam, "prefix", lambda model, states, chunk: [index[id(r)] for r in chunk]
    )

    def generate(chunk, arm, identity, slots):
        for r, j in zip(chunk, slots):
            assert (
                rows[j]["pair_id"] != r["pair_id"]
                and rows[j]["subject"] != r["subject"]
            )
        return [{"completion": rows[j]["answer"]} for j in slots]

    out = qcam.predict(
        None, SimpleNamespace(generate=generate), {}, rows, "deranged", 2
    )
    assert not any(r["correct"] for r in out)
    with pytest.raises(RuntimeError):
        derange(rows[:2], random.Random(7))


@pytest.mark.parametrize("length", [128, 448, 512, 1024, 2048])
def test_windows_reconstruct_ids_and_global_pe(length):
    from transformers import BatchEncoding

    spans = windows(length)
    assert all(b - a <= 448 for a, b, _, _ in spans)
    assert [a for a, *_ in spans] == [64 * i for i in range(len(spans))]
    assert [j for _, _, lo, hi in spans for j in range(lo, hi)] == list(range(length))

    class Tokenizer:
        cls_token_id, sep_token_id = 0, 0

        def encode(self, text, **kw):
            return list(range(1, length + 1))

        def pad(self, d, **kw):
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(r) for r in d["input_ids"]], batch_first=True
            )
            assert ids.shape[1] <= 512
            return BatchEncoding({"input_ids": ids})

    encoder = SimpleNamespace(
        tokenizer=Tokenizer(),
        device="cpu",
        model=lambda input_ids: SimpleNamespace(
            last_hidden_state=input_ids[:, :, None]
        ),
    )
    result = contextual(encoder, "text")
    assert result[:, 0].tolist() == list(range(1, length + 1))
    pe = global_pe(length, 128, "cpu")
    assert len(pe.unique(dim=0)) == length
    torch.testing.assert_close(pe[:, 0], torch.arange(length).float().sin())


@pytest.mark.parametrize("fmt,bpt,atol", [("int8", 130, 0.025), ("bf16", 256, 0.016)])
def test_payload_and_rms(fmt, bpt, atol):
    x = torch.randn(2048, 128)
    text = " entity" * 2048
    encoded = pack_states(x, text, fmt)
    assert len(encoded) == 2048 * bpt <= 64 * len(text.encode())
    torch.testing.assert_close(unpack_states(encoded, fmt), x, atol=atol, rtol=0.001)
    with pytest.raises(ValueError, match="64 times"):
        pack_states(x, "t", fmt)
    model = QCAMv2(64, 0.031, width=32)
    assert model.gate_logit.sigmoid().item() == pytest.approx(0.1)
    slot = model(
        x[:7][None],
        x[:31][None],
        torch.zeros(1, 7, dtype=torch.bool),
        torch.zeros(1, 31, dtype=torch.bool),
    )
    assert slot.shape == (1, 16, 64)
    assert slot.square().mean().sqrt().item() == pytest.approx(0.031, rel=0.05)
    assert lr_at(100) == pytest.approx(3e-4) and lr_at(1500) == pytest.approx(1e-5)


def test_frozen_hashes_and_condition():
    reader = Reader.__new__(Reader)
    encoder = Reader.__new__(Reader)
    reader.decoder = torch.nn.Linear(8, 3).requires_grad_(False)
    encoder.decoder = torch.nn.Linear(5, 8).requires_grad_(False)
    projector = Projector(8, 8)
    vecs = encoder.decoder(torch.randn(4, 5))
    projector.condition(vecs, "center-rms")
    assert (
        (vecs - projector.center) * projector.gain
    ).square().mean().sqrt().item() == pytest.approx(0.25)
    hashes = (reader.fingerprint(), encoder.fingerprint())
    reader.decoder(projector(vecs)).sum().backward()
    assert hashes == (reader.fingerprint(), encoder.fingerprint())
    assert all(
        not p.requires_grad for m in (reader, encoder) for p in m.decoder.parameters()
    )


def test_gate_selection_scoring_and_blind_retrieval():
    hw = {"models": {"qwen": {"ghw_pass": False}, "qwen17": {"ghw_pass": True}}}
    cells = [
        dict(dataset=d, thinking=t, decoder="qwen17", arm="text", accuracy=0.8)
        for d, t in (("binding", False), ("longstream-2048", True))
    ]
    assert reader_choice(cells, hw)["target_decoder"] == "qwen17"
    assert reader_choice(cells[1:], hw)["target_decoder"] is None
    assert score_answer("reasoning without stop", "gold", True)["prediction"] == ""
    score = score_answer("<think>...</think>  WHITE ", "white", True)
    assert failure_category({"answer": "white"}, score) == "capitalization"
    row = {
        "question": "Harbor color?",
        "sentences": ["Harbor color is red."] + ["Other unit."] * 100,
    }
    tok = SimpleNamespace(encode=lambda s, **kw: s.split())
    evidence = selective_text(row, tok, 100)
    assert "Harbor" in evidence and len(tok.encode(evidence)) <= 100


def test_ep32_auditor_accepts_matched_evidence_and_rejects_tampering(tmp_path):
    import gzip
    import json
    from pcl.protocol import SEEDS
    from pcl.qcam_v2 import comparisons, verify_qcam

    items, cells = [], []
    for regime in ("A", "B"):
        for seed in SEEDS:
            cells.append(
                dict(
                    regime=regime,
                    seed=seed,
                    peak_reserved_bytes=128,
                    both=1.0,
                    exact=1.0,
                    swapped=1.0,
                    passes=True,
                )
            )
            for arm in ("latent", "deranged", "pooled", "text", "empty"):
                for item in range(256):
                    for swapped in (0, 1):
                        raw = " RED " if arm in ("latent", "text") else "blue"
                        score = score_answer(raw, "red")
                        items.append(
                            dict(
                                regime=regime,
                                seed=seed,
                                arm=arm,
                                item=item,
                                swapped=swapped,
                                completion=raw,
                                answer="red",
                                **score,
                                correct=score["correct_casefold"],
                                payload_bytes=130,
                                text_bytes=4,
                            )
                        )
    c1, c2 = comparisons(items)
    provenance = [
        dict(
            regime=r,
            decoder_sha256="a" * 64,
            encoder_sha256="b" * 64,
            decoder_after_sha256="a" * 64,
            encoder_after_sha256="b" * 64,
        )
        for r in ("A", "B")
    ]
    report = {
        "pass": True,
        "cells": cells,
        "C_Q1": c1,
        "C_Q2": c2,
        "decoder": "qwen",
        "provenance": provenance,
    }
    path = tmp_path / "qcam-v2.json"
    path.write_text(json.dumps(report))
    with gzip.open(tmp_path / "qcam-v2.jsonl.gz", "wt", encoding="utf-8") as file:
        for r in items:
            file.write(json.dumps(r) + "\n")
    assert verify_qcam(tmp_path) == {"E-P3-2": True}
    report["C_Q2"]["difference"] = 0
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="paired outcomes"):
        verify_qcam(tmp_path)


def test_trace_times_first_and_subsequent_tokens(monkeypatch):
    from unittest.mock import Mock

    times = iter((1.0, 1.4, 2.0))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(breakeven.time, "perf_counter", lambda: next(times))
    decoder = Mock(return_value=SimpleNamespace(logits=torch.ones(1, 1, 3)))
    engine = SimpleNamespace(
        reader=SimpleNamespace(decoder=decoder),
        prompt=torch.ones(1, 2, dtype=torch.long),
        token=torch.zeros(1, 1, dtype=torch.long),
        cache=Mock(),
        graph=Mock(),
    )
    assert breakeven.trace(engine, last=4)[4] == pytest.approx([0.4, 0.2, 1.0])
    assert engine.graph.replay.call_count == 3


def test_budget_projection_stops_after_first_tenth_in_exploratory(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    times = iter((0.0, 500.0, 501.0))
    budget = breakeven.StageBudget("ep32", 1.0, 100, lambda: next(times))
    budget.advance(9)
    with pytest.raises(RuntimeError, match="125%"):
        budget.advance(1)
    assert (tmp_path / "results/exploratory/phase3/ep32-budget-stop.json").is_file()
