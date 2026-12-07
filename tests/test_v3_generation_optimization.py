import numpy as np
import pytest
import torch
from transformers import BatchEncoding, Qwen3Config, Qwen3ForCausalLM

from pcl.models import checkpoint
from pcl.natural_extractor import FrozenLanguageModel
from pcl.reader import Reader
from pcl.stream_v3 import partition


@torch.inference_mode()
def reference(reader, prompt, limit):
    text = reader.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    inputs = reader.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(reader.device)
    generated = reader.decoder.generate(
        **inputs, do_sample=False, max_new_tokens=limit,
        return_dict_in_generate=True, output_scores=True,
    )
    tokens = generated.sequences[0, inputs.input_ids.shape[1]:]
    logp = reader.decoder.compute_transition_scores(
        generated.sequences, generated.scores, normalize_logits=True,
    )
    return reader.tokenizer.decode(tokens, skip_special_tokens=True), float(logp[0].mean())


def test_complete_tokens_preserves_truncated_trace_and_mean_logp():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, text, **kwargs):
            ids = torch.tensor([[int(x) for x in text.split()]])
            return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

        def decode(self, tokens, **kwargs):
            return " ".join(str(int(token)) for token in tokens)

    reader = Reader.__new__(Reader)
    reader.device, reader.pad, reader.stops = torch.device("cpu"), 0, set()
    reader.tokenizer = Tokenizer()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        reader.decoder = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            pad_token_id=0, eos_token_id=None,
        )).eval()
    prompt = "1 5 4 3"
    expected = reference(reader, prompt, 7)
    assert len(expected[0].split()) == 7
    assert reader.complete_tokens(reader.tokenizer(prompt), 7) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_frozen_complete_matches_local_qwen_generate_on_gpu():
    for name in ("qwen17", "mpnet"):
        try:
            checkpoint(name)
        except FileNotFoundError as exc:
            pytest.skip(str(exc))
    torch.cuda.reset_peak_memory_stats()
    model = FrozenLanguageModel("cuda")
    for prompt in (
        "Return only the JSON array [1, 2, 3].",
        "The room is green. Which color is the room? Answer with one color.",
    ):
        expected = reference(model.reader, prompt, 384)
        assert model.complete(prompt) == expected

    world = next(partition(7, True, 128))
    prompts = []
    for query in world["queries"]:
        qvec = model.vector(query["question"])
        visible = [turn["text"] for turn in world["turns"] if turn["observed"] <= query["observed"]]
        top = sorted(visible, key=lambda text: float(np.dot(qvec, model.vector(text))), reverse=True)[:3]
        prompts.append(dict(question=query["question"], statement="\n".join(top)))
    assert len(prompts) == 12
    expected_rows = model.reader.generate(prompts, "text", batch_size=1)
    batched_rows = model.reader.generate_flat(prompts, batch_size=16)
    for expected_row, actual_row in zip(expected_rows, batched_rows, strict=True):
        tokens = actual_row["generated_ids"]
        end = next((i + 1 for i, t in enumerate(tokens) if t in model.reader.stops), len(tokens))
        assert tokens[:end] == expected_row["generated_ids"]
        assert actual_row["completion"] == expected_row["completion"]
    assert torch.cuda.max_memory_reserved() <= 7.5 * 2**30
