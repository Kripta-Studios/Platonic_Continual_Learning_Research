"""CPU regression tests for E-P3-1 batched greedy decoding."""

import io
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from pcl import reader_gate
from pcl.reader import Reader


@pytest.mark.parametrize("fixed", [None, 6])
def test_greedy_matches_generate_with_left_padding_and_staggered_stops(fixed, monkeypatch):
    reader = Reader.__new__(Reader)
    reader.device, reader.pad, reader.stops = "cpu", 0, {6, 8}
    reader.decoder = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        pad_token_id=0, eos_token_id=[6, 8],
    )).eval()
    reader.embeddings = reader.decoder.get_input_embeddings()
    reader.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: " ".join(map(str, ids)))
    reader.parts = lambda row, evidence, training: (row, [], [])
    rows = [[1, 2], [1, 2, 3, 4], [1], [1, 2, 3, 4, 5, 6]]

    calls = []

    def predictable_tokens(module, args, kwargs, output):
        # Distinct unpadded positions make rows reach different EOS IDs and
        # expose position/mask mistakes even when argmax would tie by chance.
        positions = kwargs["position_ids"]
        calls.append((positions.tolist(), kwargs["attention_mask"].tolist(),
                      int(output.past_key_values.get_seq_length())))
        output.logits.fill_(-1)
        output.logits[:, -1].scatter_(1, positions[:, -1:] + 3, 1)

    reader.decoder.register_forward_hook(predictable_tokens, with_kwargs=True)
    embed, mask, _ = reader.batch(rows, "text")
    reference = reader.decoder.generate(
        inputs_embeds=embed, attention_mask=mask, do_sample=False, use_cache=True,
        pad_token_id=0, max_new_tokens=fixed or 16,
        **({"eos_token_id": None} if fixed else {}),
    ).tolist()
    reference_calls = calls.copy()
    calls.clear()
    monkeypatch.setattr(reader.decoder, "generate", lambda **kw: pytest.fail("expected direct decoding"))
    result = reader.generate(rows, "text", fixed_output_tokens=fixed)
    assert [r["generated_ids"] for r in result] == reference
    assert calls == reference_calls
    assert len(calls) == (fixed or 4)
    assert [r["completion"] for r in result] == ["4 5", "", "3 4 5", ""]
    assert not any(r["truncated"] for r in result)
    assert reference[1] == ([6, 7, 8, 9, 10, 11] if fixed else [6, 0, 0, 0])


def test_reader_budget_for_full_registered_grid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    budget = reader_gate.reader_budget()
    assert budget.stage == "reader0"
    # Both decoders keep all direct rows and omit 512 + 256 + 256 empty thinking rows each.
    assert budget.units == 6144 + 16 * 4096
    assert budget.limit == 9000
    # At exactly half the weighted work, 5625 seconds projects to the 11250-second limit.
    budget.started = 0
    budget.clock = lambda: 5625
    budget.advance(budget.units // 2)
    budget.clock = lambda: 5626
    with pytest.raises(RuntimeError, match="125%"):
        budget.advance(1)


@pytest.mark.parametrize("initial_size", [2, 4], ids=["normal", "oom-retry"])
@pytest.mark.parametrize("thinking,units_per_row", [(False, 1), (True, 16)])
def test_gate_batches_rows_and_charges_mean_time(monkeypatch, initial_size, thinking, units_per_row):
    decoder, dataset = "qwen17", "longstream-2048"
    monkeypatch.setitem(reader_gate.BATCH_SIZES[decoder], "selective-300", initial_size)
    reader = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda text, **kw: text.split()))
    batches, charges = [], []

    def generate(chunk, evidence, batch_size):
        batches.append([r["item"] for r in chunk])
        assert evidence == "text" and batch_size >= len(chunk)
        assert all(r["statement"] == r["sentences"][0] for r in chunk)
        if len(chunk) > 2:
            raise torch.cuda.OutOfMemoryError("batch too large")
        prefix = "<think></think>" if thinking else ""
        return [{"completion": prefix + r["answer"]} for r in chunk]

    reader.generate = generate
    rows = [dict(item=i, answer=str(i), subject=f"subject{i}", statement="full text",
                 sentences=[f"support {i}"], evidence=[0]) for i in range(5)]
    monkeypatch.setattr(reader_gate, "selective_text", lambda row, tok, k: row["sentences"][0])
    times = iter([0.] + ([0.] if initial_size == 4 else []) + [1., 3., 4., 10., 11., 16., 16.])
    monkeypatch.setattr(reader_gate, "time", SimpleNamespace(perf_counter=lambda: next(times)))
    for name in ("synchronize", "reset_peak_memory_stats", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda: 1024)
    file = io.StringIO()
    cell = reader_gate.evaluate_cell(reader, rows, dataset, decoder, "selective-300", thinking,
                                     file, SimpleNamespace(advance=charges.append))
    records = [json.loads(line) for line in file.getvalue().splitlines()]
    failed_attempt = [[0, 1, 2, 3]] if initial_size == 4 else []
    assert batches == failed_attempt + [[0, 1], [2, 3], [4]]
    assert [r["item"] for r in records] == list(range(5))
    assert charges == [2 * units_per_row, 2 * units_per_row, units_per_row]
    assert [r["seconds"] for r in records] == [1, 1, 3, 3, 5]
    assert [r["gold"] for r in records] == [str(i) for i in range(5)]
    assert all(r["retrieval_tokens"] == 2 and r["support_recall"] == 1 for r in records)
    assert cell["accuracy"] == cell["raw_accuracy"] == 1 and cell["n"] == 5
