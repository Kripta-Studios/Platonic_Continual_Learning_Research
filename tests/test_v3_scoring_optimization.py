import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BatchEncoding

from pcl import natural_extractor
from pcl.models import checkpoint
from pcl.natural_extractor import FrozenLanguageModel
from pcl.stream_v3 import world
from pcl.support_gate import contextual_pmi, scores


def test_vector_cache_preserves_masked_chunk_pooling(monkeypatch):
    calls = []

    def tokenizer(text, **kwargs):
        return BatchEncoding(dict(input_ids=torch.tensor([[1, 2], [3, 0]]),
                                  attention_mask=torch.tensor([[1, 1], [1, 0]]),
                                  overflow_to_sample_mapping=torch.tensor([0, 0])))

    def encode(input_ids, attention_mask):
        calls.append(input_ids.device.type)
        states = torch.stack((input_ids.float(), torch.ones_like(input_ids)), dim=-1)
        return SimpleNamespace(last_hidden_state=states)

    def encoder(name, device, max_length):
        return SimpleNamespace(model=encode, tokenizer=tokenizer, device=device)

    monkeypatch.setattr(natural_extractor, "Reader", lambda *args, **kwargs: None)
    monkeypatch.setattr(natural_extractor, "Encoder", encoder)
    model = FrozenLanguageModel("cpu")
    expected = torch.nn.functional.normalize(torch.tensor([6., 3.]), dim=0).numpy()
    np.testing.assert_array_equal(model.vector("turn"), expected)
    np.testing.assert_array_equal(model.vector("turn"), expected)
    assert calls == ["cpu"]
    assert model.vector.cache_info().maxsize == 65536


def test_ground_precache_unique_pairs_and_scalar_misses(monkeypatch):
    model = FrozenLanguageModel.__new__(FrozenLanguageModel)
    model.reader, model._ground_cache, model._empty_ground_scores = None, {}, {}
    model.vector = lambda text: np.array([len(text), 1.0], dtype=np.float32)
    calls = []

    def score(reader, rows, evidence, *, batch_size):
        calls.append((len(rows), evidence, batch_size))
        return [len(r["answer"]) * (0.25 if evidence == "empty" else len(r["statement"]))
                for r in rows]

    monkeypatch.setattr(natural_extractor, "scores", score)
    pairs = [("a", "turn"), ("abc", "turn"), ("a", "turn2"), ("a", "turn")]
    model.precache_ground(pairs)
    assert [model.ground(*p) for p in pairs] == [8.75, 24.25, 10.75, 8.75]
    model.precache_ground(reversed(pairs))
    assert calls == [(3, "text", 32), (2, "empty", 32)]
    assert model.ground("a", "turn3") == 10.75
    assert calls[2:] == [(1, "text", 32)]
    assert model.ground("new", "text") == 24.25
    assert calls[-2:] == [(1, "text", 32), (1, "empty", 32)]


@torch.inference_mode()
def _reference_score(reader, row, evidence):
    x, mask, labels = reader.batch([row], evidence, training=True)
    hidden = reader.decoder.model(inputs_embeds=x, attention_mask=mask,
                                  position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                                  use_cache=False).last_hidden_state[0]
    target = labels[0, 1:]
    valid = target != -100
    logits = reader.decoder.lm_head(hidden[:-1][valid]).float()
    return float(logits.log_softmax(-1).gather(1, target[valid, None]).sum())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_cuda_vector_graph_equals_eager_mpnet(monkeypatch):
    try:
        checkpoint("mpnet")
    except FileNotFoundError as e:
        pytest.skip(str(e))
    monkeypatch.setattr(natural_extractor, "Reader", lambda *args, **kwargs: None)
    model = FrozenLanguageModel("cuda")
    texts = ["Amy filed a report.", "Tom filed a report.", "Report. " * 48, "Report. " * 350]
    for text in texts:
        batch = model.encoder.tokenizer(
            text, truncation=True, max_length=512, return_overflowing_tokens=True,
            padding=True, return_tensors="pt",
        ).to("cuda")
        batch.pop("overflow_to_sample_mapping")
        hidden = model.encoder.model(**batch).last_hidden_state
        pooled = (hidden * batch.attention_mask.unsqueeze(-1)).sum(dim=(0, 1))
        expected = torch.nn.functional.normalize(pooled, dim=0).float().cpu().numpy()
        np.testing.assert_array_equal(model.vector(text), expected)
    assert len(model._vector_graphs) == 1
    assert torch.cuda.max_memory_reserved() <= 7.5 * 2**30


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_scoring_equals_single_row_reference():
    try:
        checkpoint("qwen17")
        checkpoint("mpnet")
    except FileNotFoundError as e:
        pytest.skip(str(e))
    model = FrozenLanguageModel("cuda")
    pairs = []
    for i in range(32):
        c = world(i, calibration=(i % 5 == 0))["turns"][1]
        pairs.append((json.dumps([c["subject"], c["relation"], c["value"], "assert"]),
                      c["text"]))
    rows = [dict(question="What fact is supported by this turn?", statement=turn,
                 answer=claim) for claim, turn in pairs]
    yes = [_reference_score(model.reader, row, "text") for row in rows]
    no = [_reference_score(model.reader, row, "empty") for row in rows]
    unknown = [_reference_score(model.reader, dict(row, answer="Unknown"), "text")
               for row in rows]
    assert scores(model.reader, rows, "text", batch_size=32) == yes
    assert scores(model.reader, rows, "empty", batch_size=32) == no
    assert contextual_pmi(model.reader, rows) == [
        a - max(b, u) for a, b, u in zip(yes, no, unknown, strict=True)]
    model.precache_ground(pairs)
    for (claim, turn), y, n in zip(pairs, yes, no, strict=True):
        v = FrozenLanguageModel.vector(model, claim)
        np.testing.assert_array_equal(v, model.vector(claim))
        assert model.ground(claim, turn) == float(np.dot(v, model.vector(turn))) + (y - n)
    assert torch.cuda.max_memory_reserved() <= 7.5 * 2**30
