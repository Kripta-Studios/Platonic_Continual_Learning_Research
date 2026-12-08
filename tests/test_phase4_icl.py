"""Unit tests for Phase 4 Experiment A2 (max_new_tokens, decisive coverage, trace parsing)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from pcl.phase4_icl import audit_retrieval_coverage, decisive_sentences, score_thinking_trace
from pcl.reader import Reader


def test_reader_generate_max_new_tokens_validation_and_limit(monkeypatch):
    reader = Reader.__new__(Reader)
    reader.device, reader.pad, reader.stops = "cpu", 0, {6, 8}
    reader.thinking = True
    reader.decoder = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        pad_token_id=0, eos_token_id=[6, 8],
    )).eval()
    reader.embeddings = reader.decoder.get_input_embeddings()
    reader.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: " ".join(map(str, ids)))
    reader.parts = lambda row, evidence, training: (row, [], [])

    seen_limits = []

    def fake_greedy(model_inputs, mask, limit, **kwargs):
        seen_limits.append(limit)
        return torch.tensor([[6]]), []

    monkeypatch.setattr(reader, "_greedy", fake_greedy)
    reader.generate([[1, 2]], "text")
    reader.generate([[1, 2]], "text", max_new_tokens=512)
    reader.generate([[1, 2]], "text", max_new_tokens=1024)
    assert seen_limits == [256, 512, 1024]

    with pytest.raises(ValueError, match="max_new_tokens"):
        reader.generate([[1, 2]], "text", max_new_tokens=0)


def test_decisive_sentences_and_trace_scorer():
    h1, h2 = decisive_sentences(0)
    assert "now works under" in h1
    assert "moved operations to" in h2

    # Mock full-passage rows containing both decisive sentences
    row = {
        "item": 0,
        "statement": f"Preamble. {h1} Distractor. {h2}",
        "sentences": ["Preamble.", h1, "Distractor.", h2],
        "question": "Where is the team leading Amber office based?",
        "answer": "Lake Falls",
        "subject": "Amber Bay",
        "first_hop": "Dawn Park team",
    }
    tok = SimpleNamespace(encode=lambda text, **kw: text.split())
    cov = audit_retrieval_coverage([row], tok, budgets=(50,))
    assert cov["text"]["both_rate"] == 1.0

    open_trace = score_thinking_trace("<think>Probably Lake Falls", "Lake Falls", True, row, [1, 2, 3], True)
    assert open_trace["closed_think"] is False
    assert open_trace["gold_in_think"] is True
    assert open_trace["correct_casefold"] is False

    closed_trace = score_thinking_trace("<think>Done</think>\nLake Falls", "Lake Falls", True, row, [1, 2, 3, 4], False)
    assert closed_trace["closed_think"] is True
    assert closed_trace["correct_raw"] is True
    assert closed_trace["error"] == "correct"
