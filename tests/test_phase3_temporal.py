import ast
from dataclasses import asdict, replace
import hashlib
import gzip
import inspect
import json
from pathlib import Path
import random

import numpy as np
import pytest

from pcl import entity_linker, natural_extractor, oaks_phase2, stream_v3, support_gate
from pcl.belief_store import AdaptiveSupport, BeliefStore, Claim
from pcl.entity_linker import EntityLinker
from pcl.natural_extractor import NaturalExtractor
from pcl.protocol import validate_panel
from pcl.temporal_search import NaturalTemporalSearch


class FixtureModel:
    def __init__(self):
        self.payload = []
        self.grounding = 1.0

    def vector(self, text):
        return np.array([1.0, 0.0])

    def complete(self, prompt):
        self.prompt = prompt
        return json.dumps(self.payload), -0.1

    def ground(self, claim, text):
        return self.grounding


def test_k1_primary_invariance():
    with pytest.raises(ValueError, match="k=1"):
        stream_v3.primary_summary([{"k": 1}, {"k": 2}])
    with pytest.raises(ValueError):
        stream_v3.run(None, k=2)
    for noise in (0.1, 0.25):
        rng = random.Random(29)
        independent = [
            all(stream_v3.witness_losses(rng, noise, 2)) for _ in range(12000)
        ]
        correlated = [
            all(stream_v3.witness_losses(rng, noise, 2, 0.5)) for _ in range(12000)
        ]
        assert np.mean(independent) < np.mean(correlated) < noise


def test_adaptive_support_margin_non_inverted():
    scores = [AdaptiveSupport.margin(0.9, 0.1, n) for n in range(2, 129)]
    assert np.all(np.diff(scores) < 0)
    assert scores[0] == pytest.approx(0.8 - np.sqrt(2 * np.log(2) / 768))
    for risk in (0.2, 0.5, 0.8):
        assert AdaptiveSupport.margin(0.7, 0.1, 2, retract_risk=risk) < scores[-1]
    with pytest.raises(ValueError):
        AdaptiveSupport.margin(1.1, 0, 1)


def test_no_oracle_aliases_or_template_regex_leak():
    for component in (natural_extractor, entity_linker, NaturalTemporalSearch):
        tree = ast.parse(inspect.getsource(component))
        assert not any(
            isinstance(n, ast.arg) and n.arg == "aliases" for n in ast.walk(tree)
        )
        assert not any(
            isinstance(n, ast.Attribute) and n.attr == "fullmatch"
            for n in ast.walk(tree)
        )


def test_long_horizon_stable_t20_t50():
    w = stream_v3.world(1)
    store = BeliefStore()
    for t in w["turns"]:
        c = Claim(**t)
        store.add(c)
        if c.subject != w["turns"][0]["subject"]:
            store.mark_gap(c.observed, c.valid, [c.subject], c.text)
    first = store.claims["1"]
    for tick in (1, 20, 50):
        [(c, status, score)] = store.versions(first.subject, first.relation, tick, tick)
        assert c == first and status == "ACTIVE" and score == pytest.approx(np.log(99))


def test_symmetric_relation_bidirectional():
    model = FixtureModel()
    store = BeliefStore()
    store.add(Claim("1", "S", "partners", "T", 1, 1, "The offices share a team."))
    store.add(Claim("2", "S", "recognizes", "S", 2, 2, "Self certification"))
    search = NaturalTemporalSearch(
        store, EntityLinker(model.vector, 0.9), model, {"partners"}
    )
    assert search.rank("question", "T", "partners", 3, 3)[0][1] == "S"
    assert search.rank("question", "S", "partners", 3, 3)[0][1] == "T"
    assert search.rank("question", "S", "recognizes", 3, 3)[0][1] == "S"


def test_coref_misbinding_no_lexical_shortcut():
    for level in (0.1, 0.25):
        emitted = []
        rng = random.Random(7)
        for i in range(128):
            w = stream_v3.world(i)
            c = Claim(**w["turns"][7])
            wrong = w["turns"][1]["value"]
            store = BeliefStore()
            stream_v3.inject(store, c, rng, level, "misbinding", wrong)
            emitted.extend(c for c in store.claims.values() if c.subject == wrong)
        assert emitted and not any(c.subject in c.text for c in emitted)


def test_oaks_phase2_same_patch_and_immutability(tmp_path):
    q = "Who dropped more objects, Anne or Sue?"
    assert oaks_phase2.answer(q, []) == "Equal"
    assert oaks_phase2.answer(q, [], True) == "same"
    assert len(set(oaks_phase2.ARMS.values())) == 4
    expected = next(
        line.split()[0]
        for line in Path("results/SHA256SUMS").read_text().splitlines()
        if line.endswith("phase2/oaks.json")
    )
    assert (
        hashlib.sha256(Path("results/phase2/oaks.json").read_bytes()).hexdigest()
        == expected
    )
    with pytest.raises(ValueError):
        oaks_phase2.run(Path("results/phase2"), True)
    assert (
        oaks_phase2.extract(
            {"data": {"chunks": {"1": "Anne moved", "2": "to the study."}}}
        )
        == []
    )
    worlds = {
        "x": {
            "data": {
                "qas": {
                    "q": {
                        "question_type": "t",
                        "question_id": "abc",
                        "chunk_to_answer": {"1": ["red"], "2": ["blue"]},
                    }
                }
            }
        }
    }
    rows = oaks_phase2.disjoint_panel(
        worlds, [{"stream": "x", "qid": "abc", "tick": 1}]
    )
    assert [r["tick"] for r in rows] == [2]


def test_frozen_three_scalars_sha256_contract(tmp_path):
    config = support_gate.FrozenSupport(2.0, 0.1, 0.05)
    assert set(asdict(config)) == {"tau_overwrite", "tau_pmi", "alpha_target"}
    path = tmp_path / "scalars.json"
    config.save(path)
    assert support_gate.FrozenSupport.load(path, config.digest()) == config
    wrong = json.loads(path.read_bytes())
    wrong["scalars"]["tau_pmi"] = 0.0
    path.write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="hash"):
        support_gate.FrozenSupport.load(path, config.digest())


def test_calibration_parity_n128_and_aci_update():
    cal = list(stream_v3.partition(7, True, 128))
    test = list(stream_v3.partition(7, False, 256))
    assert {w["world"] for w in cal}.isdisjoint(w["world"] for w in test)
    cumulative, symmetric = stream_v3.relation_schema(cal)
    assert "visit" in cumulative and "collaborates" in symmetric
    with pytest.raises(ValueError):
        stream_v3.relation_schema(test)
    rows = [
        dict(
            world=w["world"],
            split="cal",
            seed=w["seed"],
            condition=condition,
            available=True,
            truth="yes",
            answer="yes",
            ground_logodds=2.0,
            pmi=1.0,
            margin=0.8,
        )
        for w in cal
        for condition in support_gate.CONDITIONS
    ]
    config, gate = support_gate.calibrate(rows, 7)
    assert config.tau_overwrite < 2 and config.tau_pmi == 1.0
    with pytest.raises(ValueError):
        support_gate.calibrate(rows[:100], 7)
    for _ in range(1000):
        gate.observe(0.2, True)
    assert gate.alpha == 0.005
    for _ in range(1000):
        gate.observe(0.8, False)
    assert gate.alpha == 0.25


def test_stream_v3_gap_separation():
    c = Claim("a", "s", "r", "v", 1, 1, "source")
    for sensor in (True, False):
        s = BeliefStore()
        s.add(c)
        stream_v3.inject(
            s,
            replace(c, id="b", valid=3, observed=4),
            random.Random(7),
            1.0,
            "omission",
            "other",
            sensor=sensor,
        )
        assert s.values("s", "r", 3, 3) == ["v"]
        assert s.values("s", "r", 3, 4) == (["v"] if sensor else [])
        assert bool(s.gaps) != sensor
    panel = [dict(seed=s, item=i, stratum="g") for s in (7, 17, 29) for i in range(256)]
    validate_panel(panel)
    with pytest.raises(ValueError):
        validate_panel([*panel, panel[-1]])
    with pytest.raises(ValueError):
        validate_panel([*panel[:-1], dict(panel[-1], item=1000)])


def test_contextual_pmi_against_unknown(monkeypatch):
    calls = []

    def score(reader, rows, evidence, *, batch_size):
        assert batch_size == 32
        calls.append((rows[0]["answer"], evidence))
        return [
            -0.1
            if rows[0]["answer"] == "Unknown"
            else -2
            if evidence == "empty"
            else -0.3
        ]

    monkeypatch.setattr(support_gate, "scores", score)
    assert support_gate.contextual_pmi(None, [dict(answer="X")]) == pytest.approx(
        [-0.2]
    )
    assert len(calls) == 3


def test_natural_extraction_grounding_linking_and_parse_failures():
    model = FixtureModel()
    linker = EntityLinker(model.vector, 0.8)
    store = BeliefStore(tau_overwrite=0.1, detect_conflicts=True)
    extractor = NaturalExtractor(model, linker, store)
    text = "National Academy is also called Academy."
    model.payload = [
        dict(
            subject="Academy",
            relation="alias",
            value="National Academy",
            op="assert",
            evidence_span=text,
            confidence=0.99,
            valid_hint=None,
        )
    ]
    extractor.ingest(text, 1)
    assert linker.resolve("Academy", text, 0) == "Academy"
    assert linker.resolve("Academy", text, 1) == "National Academy"
    assert linker.resolve("NA", text, 1) == "National Academy"
    model.payload[0]["evidence_span"] = "invented"
    assert extractor.ingest("Academy files a change", 2) == []
    assert store.gaps[0].entities == {"National Academy"}
    assert extractor.extract_fail_rate == 0.5
    with pytest.raises(ValueError):
        extractor.ingest("past", 1)


def test_conflict_hysteresis_and_reversible_multihop():
    store = BeliefStore(["path"], tau_overwrite=1.0, detect_conflicts=True)
    for c in (
        Claim("1", "A", "path", "B", 1, 1, "leading match"),
        Claim("2", "A", "path", "C", 1, 1, "second path"),
        Claim("3", "C", "next", "D", 1, 1, "tail"),
    ):
        store.add(c)
    model = FixtureModel()
    search = NaturalTemporalSearch(store, EntityLinker(model.vector, 0.9), model)
    plan = dict(operator="multi_hop", subject="A", relation="path", argument="next")
    assert search.execute(plan, "leading match", 1, 1) == "D"
    store.add(Claim("4", "C", "next", "X", 1, 2, "other"))
    assert search.execute(plan, "leading match", 1, 2) is None
    assert {s for _, s, _ in store.versions("C", "next", 1, 2)} == {"CONFLICT"}
    store.revise("4", 3, -9.0)
    assert search.execute(plan, "leading match", 1, 3) == "D"
    with pytest.raises(ValueError):
        store.add(Claim("bad", "X", "next", "Q", 1, 1, "missing", depends=("bad",)))


def test_frozen_calibration_replay_and_incomplete_logs(tmp_path):
    worlds = list(stream_v3.partition(7, True, 128))
    records = [
        dict(
            world=w["world"],
            seed=w["seed"],
            split="cal",
            stratum=q["stratum"],
            condition="stable" if q["stratum"].startswith("stable") else q["stratum"],
            truth=q["truth"],
            answer=q["truth"],
            available=q["truth"] is not None,
            ground_logodds=2.0,
            pmi=1.0,
            margin=0.8,
        )
        for w in worlds
        for q in w["queries"]
    ]
    config, gate = support_gate.calibrate(records, 7)
    config.save(tmp_path / "support-frozen.json")
    state = stream_v3._calibration_state(
        config, gate, stream_v3.relation_schema(worlds)
    )
    path = tmp_path / "support-calibration.json"
    path.write_text(json.dumps(state))
    with gzip.open(
        tmp_path / "support-calibration-paired.jsonl.gz", "wt", encoding="utf-8"
    ) as log:
        log.writelines(json.dumps(r) + "\n" for r in records)
    actual, _ = stream_v3._replay_calibration(tmp_path)
    assert actual.digest() == config.digest()
    path.write_text(json.dumps(dict(state, alpha=0.2)))
    with pytest.raises(ValueError, match="calibration changed"):
        stream_v3._replay_calibration(tmp_path)
    with pytest.raises(ValueError, match="Incomplete"):
        stream_v3._check_rows([], True)
    with gzip.open(tmp_path / "events.gz", "wt") as log:
        log.write(json.dumps(dict(seed=9, item=1, observed=1)) + "\n")
    with pytest.raises(ValueError, match="unknown extracted turn"):
        stream_v3._event_metrics(tmp_path / "events.gz")


def test_paired_contrast_resamples_worlds():
    rows = [
        dict(
            seed=s,
            item=i,
            k=1,
            noise=0.1,
            noise_kind="omission",
            stratum="two_hop",
            prediction=5 if i % 2 else 4,
            truth=5,
            baseline=0,
        )
        for i in range(256)
        for s in (7, 17, 29)
    ]
    r = stream_v3._contrast(rows, "omission", {"two_hop"})
    assert r["units"] == 256 and r["draws"] == 10000 and r["difference"] == 0.5
    assert 0 < r["ci95"][0] < 0.5 < r["ci95"][1] and r["p"] < 0.0125


def test_link_threshold_calibrated_only_on_disjoint_worlds():
    vec = FixtureModel().vector
    assert entity_linker.calibrate_links(stream_v3.partition(7, True, 128), vec) == 1.0
    with pytest.raises(ValueError):
        entity_linker.calibrate_links(stream_v3.partition(7, False, 256), vec)
