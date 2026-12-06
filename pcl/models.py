"""Local-only adapters. Cache paths or explicit checkpoint directories are accepted."""
from pathlib import Path
import os

import torch
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import AutoModel, AutoTokenizer

RELEASES = {
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ""),
    "jepa": ("galilai-group/platonic-captioner-photo", "text_jepa"),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", ""),
    "qwen": ("Qwen/Qwen3-0.6B", ""),
    "qwen17": ("Qwen/Qwen3-1.7B", ""),
}
PINNED = {
    "minilm": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
    "jepa": "c93499dfd07fc19c03469074216d9ae26f409f39",
    "mpnet": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
    "qwen": "c1899de289a04d12100db370d81485cdf75e47ca",
    "qwen17": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
}


def checkpoint(name):
    override = os.environ.get("PCL_" + name.upper())
    if override:
        path = Path(override)
    else:
        repo, subfolder = RELEASES[name]
        cache = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
        path = cache / "snapshots" / PINNED[name] / subfolder
        ref = cache / "refs/main"
        if not (path / "config.json").is_file() and ref.is_file():
            path = cache / "snapshots" / ref.read_text().strip() / subfolder
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Set PCL_{name.upper()} to an existing checkpoint directory")
    return path


class Encoder:
    def __init__(self, name, device="cuda", max_length=64):
        if name not in ("mpnet", "jepa", "minilm"):
            raise ValueError(name)
        self.name = name
        self.path = checkpoint(name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            self.path, local_files_only=True, add_pooling_layer=False
        ).to(device).eval().requires_grad_(False)
        self.device = device
        capacity = self.model.config.max_position_embeddings
        if self.model.config.model_type in ("mpnet", "roberta", "xlm-roberta"):
            capacity -= self.model.config.pad_token_id + 1
        if not 1 <= max_length <= capacity:
            raise ValueError(f"max_length must be between 1 and {capacity}")
        self.max_length = max_length
        self.tokenizer.model_max_length = max_length

    def _batches(self, texts, batch_size):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[start:start + batch_size], return_tensors="pt",
                                   padding=True, truncation=False).to(self.device)
            if batch.input_ids.shape[1] > self.max_length:
                raise ValueError(f"Record exceeds the {self.max_length}-token evidence limit")
            hidden = self.model(**batch).last_hidden_state
            yield hidden, batch.attention_mask

    @torch.inference_mode()
    def token_states(self, texts, projection, batch_size=32):
        """Return unpadded BF16 contextual states under one frozen input projection."""
        projection = projection.to(self.device)
        states = []
        for hidden, mask in self._batches(texts, batch_size):
            reduced = hidden @ projection.to(hidden.dtype)
            states.extend(row[valid.bool()].bfloat16().cpu() for row,valid in zip(reduced,mask))
        return states

    @torch.inference_mode()
    def encode(self, texts, batch_size=32):
        vectors = []
        for hidden, attention_mask in self._batches(texts, batch_size):
            if self.name == "jepa":
                pooled = hidden[:, 0]
            else:
                mask = attention_mask.unsqueeze(-1)
                pooled = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1))
            vectors.append(pooled.cpu().float())
        return torch.cat(vectors)

