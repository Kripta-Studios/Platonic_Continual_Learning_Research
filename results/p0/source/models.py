"""Local-only adapters. Cache paths or explicit checkpoint directories are accepted."""
from pathlib import Path
import os

import torch
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import AutoModel, AutoTokenizer

RELEASES = {
    "jepa": ("galilai-group/platonic-captioner-photo", "text_jepa"),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", ""),
    "qwen": ("Qwen/Qwen3-0.6B", ""),
    "qwen17": ("Qwen/Qwen3-1.7B", ""),
}


def checkpoint(name):
    override = os.environ.get("PCL_" + name.upper())
    if override:
        path = Path(override)
    else:
        repo, subfolder = RELEASES[name]
        cache = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
        revision = (cache / "refs/main").read_text().strip()
        path = cache / "snapshots" / revision / subfolder
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Set PCL_{name.upper()} to an existing checkpoint directory")
    return path


class Encoder:
    def __init__(self, name, device="cuda"):
        if name not in ("mpnet", "jepa"):
            raise ValueError(name)
        self.name = name
        self.path = checkpoint(name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            self.path, local_files_only=True, add_pooling_layer=False
        ).to(device).eval().requires_grad_(False)
        self.device = device

    @torch.inference_mode()
    def encode(self, texts, batch_size=32):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[start:start + batch_size], return_tensors="pt",
                                   padding=True, truncation=False).to(self.device)
            if batch.input_ids.shape[1] > 64:
                raise ValueError("Record exceeds the shared 64-token evidence limit")
            hidden = self.model(**batch).last_hidden_state
            if self.name == "jepa":
                pooled = hidden[:, 0]
            else:
                mask = batch.attention_mask.unsqueeze(-1)
                pooled = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1))
            vectors.append(pooled.cpu().float())
        return torch.cat(vectors)

