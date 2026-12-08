"""Frozen-Qwen oracle transmission pilot with local-only checkpoints."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import transformers
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers import AutoModelForCausalLM, AutoTokenizer

from pcl.models import Encoder, RELEASES, checkpoint
from pcl.provenance import identify


ARMS = ("jepa", "mpnet")
COLORS = ("blue", "green", "red", "orange", "purple", "yellow", "black", "white")
MARK = "@@PCL_EVIDENCE@@"
SEED = 7
MAX_NEW = 16


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def checkpoint_identity(name):
    path = checkpoint(name)
    return {"release": RELEASES[name][0], **identify(path), "subdirectory": RELEASES[name][1],
            "config_sha256": digest(path / "config.json")}


def facts(stage):
    rng = random.Random(7051 if stage == "p0" else 7251)
    codes = iter(rng.sample(range(10000), 512))
    rows = []
    splits = (("p0", 32, 0),) if stage == "p0" else (
        ("bootstrap", 256, 256), ("evaluation", 128, 128),
    )
    for split, nc, nx in splits:
        prefix = {"p0": "P", "bootstrap": "B", "evaluation": "E"}[split]
        for family, count in (("category", nc), ("code", nx)):
            for i in range(count):
                field = "color" if family == "category" else "access code"
                tag = "C" if family == "category" else "X"
                subject = f"{prefix}{tag}{i:03d}"
                if family == "category":
                    old, new = rng.sample(COLORS, 2)
                else:
                    old = f"{next(codes):04d}"
                    new = f"{next(codes):04d}" if split == "evaluation" else None
                values = (old, new) if split == "evaluation" else (old,)
                for version, value in enumerate(values):
                    rows.append({
                        "id": f"{subject}-v{version}", "subject": subject,
                        "split": split, "family": family, "version": version,
                        "question": (f"Which {field} is recorded for unit {subject}?"
                                     if split == "evaluation" else f"What is the {field} of unit {subject}?"),
                        "statement": f"The {field} of unit {subject} is {value}.",
                        "answer": value,
                    })
    assert len({r["id"] for r in rows}) == len(rows)
    category_subjects = {r["subject"] for r in rows if r["family"] == "category"}
    code_subjects = {r["subject"] for r in rows if r["family"] == "code"}
    assert category_subjects.isdisjoint(code_subjects)
    if stage == "e2":
        train_subjects = {r["subject"] for r in rows if r["split"] == "bootstrap"}
        test_subjects = {r["subject"] for r in rows if r["split"] == "evaluation"}
        assert len(train_subjects) == 512 and len(test_subjects) == 256
        assert train_subjects.isdisjoint(test_subjects)
        train = {r["answer"] for r in rows if r["family"] == "code" and r["split"] == "bootstrap"}
        test = {r["answer"] for r in rows if r["family"] == "code" and r["split"] == "evaluation"}
        assert len(train) == len(test) == 256 and not train & test
        assert set("".join(test)) <= set("".join(train))
    return rows


class Projector(nn.Sequential):
    def __init__(self, input_width, hidden_size):
        super().__init__(nn.Linear(input_width, 256), nn.GELU(),
                         nn.Linear(256, 8 * hidden_size), nn.Unflatten(-1, (8, hidden_size)))
        self.register_buffer("center", torch.zeros(input_width))
        self.register_buffer("gain", torch.ones(()))

    def condition(self, vectors, mode):
        if mode == "center-rms":
            self.center.copy_(vectors.mean(0))
            rms = (vectors - self.center).square().mean().sqrt()
            if not torch.isfinite(rms) or rms <= 0:
                raise ValueError("Invalid bootstrap-vector RMS")
            self.gain.copy_(0.25 / rms)

    def forward(self, vectors):
        return super().forward((vectors - self.center) * self.gain)

    def load_checkpoint(self, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if "center" not in state and "gain" not in state:
            state = {"center": self.center, "gain": self.gain, **state}
        self.load_state_dict(state)


class ExactDecodeGraph:
    """Capture fixed-shape Qwen layers, keeping native attention at the exact KV length."""

    def __init__(self, decoder, batch, device):
        self.batch = batch
        self.token = torch.zeros((batch, 1), dtype=torch.long, device=device)
        self.position = torch.zeros_like(self.token)
        self.graphs = []
        self.layers = []
        self.native = ALL_ATTENTION_FUNCTIONS[decoder.config._attn_implementation]
        pool = torch.cuda.graph_pool_handle()
        recording = None

        def begin():
            nonlocal recording
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=pool)
            recording = graph
            self.graphs.append(graph)

        def end():
            nonlocal recording
            graph, recording = recording, None
            graph.capture_end()

        def boundary(module, query, key, value, attention_mask, **kwargs):
            end()
            dest = torch.empty_like(query.transpose(1, 2), memory_format=torch.contiguous_format)
            self.layers.append((module, query, key, value, dest))
            begin()
            return dest, None

        # Each replay supplies the actual KV cache to native attention between
        # graphs. Capturing attention at a padded static capacity changes BF16
        # reductions and can change the greedy answer. The registry entry only
        # exists during capture and uses an instance-specific key.
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        name = f"pcl_capture_{id(self)}"
        original = decoder.config._attn_implementation
        ALL_ATTENTION_FUNCTIONS[name] = boundary
        try:
            decoder.config._attn_implementation = name
            with torch.cuda.stream(stream):
                begin()
                try:
                    logits = decoder(input_ids=self.token, position_ids=self.position,
                                     attention_mask={"full_attention": None}, use_cache=False,
                                     logits_to_keep=1).logits
                    self.logits = logits[:, -1]
                    self.result = self.logits.argmax(-1, keepdim=True)
                except BaseException:
                    if recording is not None:
                        try:
                            end()
                        except RuntimeError:
                            pass  # An invalidated CUDA capture can also fail to end.
                    raise
                end()
        finally:
            decoder.config._attn_implementation = original
            del ALL_ATTENTION_FUNCTIONS[name]
        torch.cuda.current_stream(device).wait_stream(stream)

    def decode(self, token, position, cache, mask):
        self.token.copy_(token)
        self.position.copy_(position)
        for i, (module, query, key, value, dest) in enumerate(self.layers):
            self.graphs[i].replay()
            k, v = cache.update(key, value, i)
            result, _ = self.native(module, query, k, v, mask, scaling=module.scaling)
            dest.copy_(result)
        self.graphs[-1].replay()
        return self.result.clone()


class Reader:
    def __init__(self, device, decoder="qwen"):
        path = checkpoint(decoder)
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.decoder = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=dtype,
        ).to(device).eval().requires_grad_(False)
        self.embeddings = self.decoder.get_input_embeddings()
        self.dtype = dtype
        eos = self.decoder.generation_config.eos_token_id
        self.stops = {eos} if isinstance(eos, int) else set(eos)
        self.pad = self.tokenizer.pad_token_id
        self.parts_cache = {}

    def parts(self, row, evidence, training):
        statement = row["statement"] if evidence == "text" else MARK if evidence == "latent" else ""
        answer = row["answer"] if training else None
        thinking = getattr(self, "thinking", False)
        key = (row["question"], statement, answer, thinking)
        if key in self.parts_cache:
            return self.parts_cache[key]
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": (
                f"Evidence: {statement}\nQuestion: {row['question']}\n"
                "Reply with only the exact answer from the evidence. "
                "Do not add punctuation or explanation."
            )}],
            tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
        )
        before, after = prompt.split(MARK) if evidence == "latent" else (prompt, "")
        encode = lambda s: self.tokenizer.encode(s, add_special_tokens=False)
        pre = encode(before)
        tail = encode(after)
        if answer is None:
            self.parts_cache[key] = (pre, tail, [])
            return self.parts_cache[key]
        target = encode(after + answer)
        if not after:
            full = encode(before + answer)
            assert full[:len(pre)] == pre, "Answer retokenized the text prompt boundary"
            labels = full[len(pre):]
        else:
            assert target[:len(tail)] == tail, "Answer retokenized the latent prompt boundary"
            labels = target[len(tail):]
        assert labels and self.tokenizer.decode(labels) == answer
        labels.append(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        self.parts_cache[key] = (pre, tail, labels)
        return self.parts_cache[key]

    def batch(self, rows, evidence, prefix=None, training=False):
        parts = [self.parts(row, evidence, training) for row in rows]
        prefix_len = (prefix.size(1) if prefix is not None else 8) if evidence == "latent" else 0
        lengths = [len(pre) + prefix_len + len(tail) + (len(y) if training else 0)
                   for pre, tail, y in parts]
        width = max(lengths)
        ids = torch.full((len(rows), width), self.pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        targets = torch.full_like(ids, -100)
        insertion = []
        for i, ((pre, tail, y), length) in enumerate(zip(parts, lengths)):
            start = width - length
            insert = start + len(pre)
            insertion.append(insert)
            ids[i, start:insert] = torch.tensor(pre, dtype=torch.long)
            end = insert + prefix_len
            suffix = tail + y if training else tail
            ids[i, end:] = torch.tensor(suffix, dtype=torch.long)
            mask[i, start:] = 1
            if training:
                targets[i, width - len(y):] = torch.tensor(y, dtype=torch.long)
        # Interned prompt/answer embeddings are frozen. Replace only the declared latent slots.
        embed = self.embeddings(ids.to(self.device)).detach()
        if prefix is not None:
            pos = torch.tensor(insertion, device=self.device)[:, None]
            pos = pos + torch.arange(prefix_len, device=self.device)
            embed[torch.arange(len(rows), device=self.device)[:, None], pos] = prefix.to(self.dtype)
        mask = mask.to(self.device)
        return embed, mask, targets.to(self.device)

    def loss(self, rows, prefix):
        embed, mask, labels = self.batch(rows, "latent", prefix, training=True)
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        hidden = self.decoder.model(inputs_embeds=embed, attention_mask=mask,
                                    position_ids=pos, use_cache=False).last_hidden_state
        selected = labels[:, 1:] != -100
        logits = self.decoder.lm_head(hidden[:, :-1][selected]).float()
        return F.cross_entropy(logits, labels[:, 1:][selected])

    def _greedy(self, model_inputs, mask, limit, *, fixed_steps=False, return_scores=False):
        positions = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 0)
        if mask.is_cuda and getattr(self, "_decode_graph", None) is not None:
            if self._decode_graph.batch != mask.size(0):
                self._decode_graph = None
                torch.cuda.empty_cache()
        output = self.decoder(
            **model_inputs, attention_mask=mask, position_ids=positions,
            use_cache=True, logits_to_keep=1,
        )
        active = torch.ones((mask.size(0), 1), dtype=torch.bool, device=mask.device)
        stops = mask.new_tensor(sorted(self.stops))
        position = positions[:, -1:]
        # The single query can attend to all nonpadding keys. Retain the SDPA
        # no-mask fast path for uniform lengths, as in create_causal_mask.
        decode_mask = mask
        if mask.is_cuda:
            padded = bool((mask[:, 0] == 0).any())
            full_mask = F.pad(mask.bool(), (0, limit), value=True)
        tokens = []
        logits = output.logits[:, -1]
        scores = []
        next_tok = logits.argmax(-1, keepdim=True)
        for step in range(limit):
            if return_scores:
                # The graph reuses its output buffer on the next replay. HF
                # normalizes FP32 scores jointly over the full generated trace.
                scores.append(logits.to(dtype=torch.float32, copy=True))
            if not fixed_steps:
                next_tok = next_tok.masked_fill(~active, self.pad)
                active &= ~(next_tok == stops).any(dim=-1, keepdim=True)
            tokens.append(next_tok)
            if step + 1 == limit or (not fixed_steps and not active.any()):
                break
            position = position + 1
            if mask.is_cuda:
                if getattr(self, "_decode_graph", None) is None:
                    self._decode_graph = ExactDecodeGraph(self.decoder, mask.size(0), mask.device)
                attention_mask = None
                if padded:
                    attention_mask = full_mask[:, None, None, :mask.size(1) + step + 1]
                next_tok = self._decode_graph.decode(
                    next_tok, position, output.past_key_values, attention_mask
                )
                logits = self._decode_graph.logits
                continue
            decode_mask = torch.cat((decode_mask, torch.ones_like(next_tok)), dim=-1)
            output = self.decoder(
                input_ids=next_tok, past_key_values=output.past_key_values,
                attention_mask=decode_mask, position_ids=position, use_cache=True, logits_to_keep=1,
            )
            logits = output.logits[:, -1]
            next_tok = logits.argmax(-1, keepdim=True)
        return torch.cat(tokens, dim=1), scores

    @torch.inference_mode()
    def complete_tokens(self, inputs, max_new_tokens):
        tokens, scores = self._greedy({"input_ids": inputs.input_ids}, inputs.attention_mask,
                                      max_new_tokens, return_scores=True)
        logp = self.decoder.compute_transition_scores(tokens, scores, normalize_logits=True)
        return self.tokenizer.decode(tokens[0], skip_special_tokens=True), float(logp[0].mean())

    @torch.inference_mode()
    def generate(self, rows, evidence, projector=None, vectors=None, batch_size=32,
                 *, fixed_output_tokens=None, max_new_tokens=None):
        results = []
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            prefix = None if projector is None else projector(vectors[start:start + batch_size])
            embed, mask, _ = self.batch(chunk, evidence, prefix)
            limit = 256 if getattr(self, "thinking", False) else MAX_NEW
            if max_new_tokens is not None:
                if max_new_tokens < 1:
                    raise ValueError("max_new_tokens must be positive")
                limit = max_new_tokens
            if fixed_output_tokens is not None:
                # Time the registered number of steps; still score up to the first EOS.
                limit = fixed_output_tokens
                if limit < 1:
                    raise ValueError("fixed_output_tokens must be positive")
            tokens, _ = self._greedy({"inputs_embeds": embed}, mask, limit,
                                     fixed_steps=fixed_output_tokens is not None)
            for sequence in tokens.tolist():
                stop = next((i for i, token in enumerate(sequence) if token in self.stops), None)
                raw = self.tokenizer.decode(sequence[:stop], skip_special_tokens=False)
                results.append({
                    "condition": evidence, "completion": raw,
                    "first_token": sequence[0] if sequence else None,
                    "generated_ids": sequence, "truncated": stop is None and len(sequence) == limit,
                })
        return results

    def predict(self, rows, evidence, projector=None, vectors=None, batch_size=32):
        generations = self.generate(rows, evidence, projector, vectors, batch_size)
        return [{**row, **generation, "correct": generation["completion"].strip() == row["answer"]}
                for row, generation in zip(rows, generations)]

    @torch.inference_mode()
    def generate_flat(self, rows, batch_size=16):
        """Group flat queries while retaining the singleton BF16 kernel shapes."""
        if self.device.type != "cuda":
            return self.generate(rows, "text", batch_size=1)
        results = []
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            embeddings, mask, _ = self.batch(chunk, "text")
            caches, next_tokens, positions = [], [], []
            lengths = mask.sum(1).tolist()
            for i, length in enumerate(lengths):
                position = torch.arange(length, device=self.device).view(1, -1)
                output = self.decoder(
                    inputs_embeds=embeddings[i:i + 1, -length:],
                    attention_mask=mask[i:i + 1, -length:], position_ids=position,
                    use_cache=True, logits_to_keep=1,
                )
                caches.append(output.past_key_values)
                next_tokens.append(output.logits[:, -1].argmax(-1, keepdim=True))
                positions.append(position[:, -1:])
            del output
            sequences = [[] for _ in chunk]
            active = list(range(len(chunk)))
            for step in range(MAX_NEW):
                # One device-to-host transfer tests EOS for the entire batch.
                ids = torch.cat([next_tokens[i] for i in active]).flatten().tolist()
                for i, token in zip(active, ids, strict=True):
                    sequences[i].append(token)
                active = [i for i in active if sequences[i][-1] not in self.stops]
                if not active or step + 1 == MAX_NEW:
                    break
                graph = getattr(self, "_decode_graph", None)
                if graph is None or graph.batch != 1:
                    self._decode_graph = ExactDecodeGraph(self.decoder, 1, self.device)
                for i in active:
                    positions[i] = positions[i] + 1
                    next_tokens[i] = self._decode_graph.decode(
                        next_tokens[i], positions[i], caches[i], None
                    )
            for sequence in sequences:
                stopped = sequence[-1] in self.stops
                raw = self.tokenizer.decode(sequence[:-1] if stopped else sequence, skip_special_tokens=False)
                results.append(dict(condition="text", completion=raw, first_token=sequence[0],
                                    generated_ids=sequence, truncated=not stopped))
        return results

    def fingerprint(self):
        return fingerprint(self.decoder)


def fingerprint(module):
    h = hashlib.sha256()
    for name, param in module.named_parameters():
        h.update(name.encode())
        h.update(param.detach().cpu().contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def derange(rows, rng):
    n = len(rows)
    candidates = []
    for row in rows:
        pair = row.get("pair_id", row.get("item", row["subject"]))
        possible = [j for j, donor in enumerate(rows)
                    if pair != donor.get("pair_id", donor.get("item", donor["subject"]))
                    and row["subject"] != donor["subject"] and row["answer"] != donor["answer"]]
        rng.shuffle(possible)
        candidates.append(possible)
    owner = {}

    for i in range(n):
        # Iterative augmenting paths also handle panels above Python's recursion limit.
        path = [(i, iter(candidates[i]))]
        seen, previous = set(), {}
        while path:
            target, edges = path[-1]
            donor = next(edges, None)
            if donor is None:
                path.pop()
                continue
            if donor in seen:
                continue
            seen.add(donor)
            if donor in owner:
                occupied = owner[donor]
                previous[occupied] = target, donor
                path.append((occupied, iter(candidates[occupied])))
                continue
            owner[donor] = target
            while target != i:
                target, donor = previous[target]
                owner[donor] = target
            break
        else:
            raise RuntimeError("Could not match distinct-answer donors")
    result = [None] * n
    for donor, recipient in owner.items():
        result[recipient] = donor
    return result


def train(reader, vectors, rows, out, arm, stage, conditioning, *, seed=SEED):
    torch.manual_seed(seed)
    projector = Projector(vectors.shape[-1], reader.embeddings.embedding_dim).to(reader.device)
    projector.condition(vectors, conditioning)
    opt = torch.optim.AdamW(projector.parameters(), lr=0.001, weight_decay=0.01)
    order = torch.Generator().manual_seed(seed)
    updates = 100 if stage == "p0" else 200
    schedule = torch.cat([
        torch.randperm(len(rows), generator=order) for _ in range((8 * updates + len(rows) - 1) // len(rows))
    ])[:8 * updates].reshape(updates, 8)
    trace = []
    eval_history = []
    for step, indices in enumerate(schedule.tolist(), 1):
        opt.zero_grad(set_to_none=True)
        loss = reader.loss([rows[i] for i in indices], projector(vectors[indices]))
        loss.backward()
        grad = float(nn.utils.get_total_norm([p.grad for p in projector.parameters()]))
        if not np.isfinite(grad) or not np.isfinite(float(loss.detach())):
            raise FloatingPointError(f"{arm} at step {step}: loss={loss.item()}, grad={grad}")
        opt.step()
        trace.append({"step": step, "loss": float(loss.detach()), "projector_grad_norm": grad})
        if step % 25 == 0:
            print(f"{stage} {arm} step {step} loss {loss.item():.4f}", flush=True)
            write_rows(out / f"{arm}-training.jsonl", trace)
            if stage == "p0":
                preds = reader.predict(rows, "latent", projector, vectors)
                hits = sum(r["correct"] for r in preds)
                print(f"{stage} {arm} exact {hits}/32", flush=True)
                write_rows(out / f"{arm}-step{step}.jsonl",
                           [{**r, "vector_id": r["id"]} for r in preds])
                eval_history.append({"step": step, "exact": hits})
                if hits >= 29:
                    break
    write_json(out / f"{arm}-exposure.json", [[rows[j]["id"] for j in indices]
                                               for indices in schedule[:step].tolist()])
    torch.save(projector.state_dict(), out / f"{arm}-projector.pt")
    info = {
            "raw_vector_rms": float(vectors.square().mean().sqrt()),
            "centered_vector_rms": float((vectors - vectors.mean(0)).square().mean().sqrt()),
            "conditioning_gain": float(projector.gain),
            "updates": step, "presentations": 8 * step, "evaluation_history": eval_history,
            "trainable_parameters": sum(p.numel() for p in projector.parameters()),
            "nonzero_projector_gradient": any(t["projector_grad_norm"] > 0 for t in trace),
            "decoder_gradients_absent": all(p.grad is None for p in reader.decoder.parameters())}
    return projector, info


def evaluate(reader, projector, rows, vectors, out, arm):
    predictions = []
    rng = random.Random(7731)
    for family in ("category", "code"):
        for version in (0, 1):
            idx = [i for i, row in enumerate(rows)
                   if row["family"] == family and row["version"] == version]
            group = [rows[i] for i in idx]
            cases = [("intact", idx), ("deranged", [idx[j] for j in derange(group, rng)])]
            if version == 1:
                cases.append(("previous", [i - 1 for i in idx]))
            for condition, donors in cases:
                preds = reader.predict(group, "latent", projector, vectors[donors])
                for pred, donor in zip(preds, donors):
                    previous = condition == "previous"
                    predictions.append({
                        **pred, "condition": condition, "vector_id": rows[donor]["id"],
                        "donor_answer": rows[donor]["answer"],
                        "old_answer_correct": pred["completion"].strip() == rows[donor]["answer"] if previous else None,
                    })
    write_rows(out / f"{arm}-predictions.jsonl", predictions)
    return predictions


def metrics(rows):
    results = {}
    totals = []
    for family in ("category", "code"):
        subset = [r for r in rows if r["family"] == family]
        out = {}
        for condition in sorted({r["condition"] for r in subset}):
            arm = [r for r in subset if r["condition"] == condition]
            versions = [[r for r in arm if r["version"] == v] for v in (0, 1)]
            counts = {r["subject"]: [] for r in arm}
            for r in arm:
                counts[r["subject"]].append(r["correct"])
            out[condition] = {
                "exact": sum(r["correct"] for r in arm), "n": len(arm),
                "by_version": [{"exact": sum(r["correct"] for r in rs), "n": len(rs)} for rs in versions],
                "both_correct": sum(len(values) == 2 and all(values) for values in counts.values())
                if all(versions) else None,
                "pairs": len(counts) if all(versions) else None,
                "old_answer_correct": sum(r["old_answer_correct"] for r in arm)
                if condition == "previous" else None,
                "truncated": sum(r["truncated"] for r in arm),
            }
        if "intact" in out:
            by_id = {(r["id"], r["condition"]): int(r["correct"]) for r in subset}
            ids = sorted(r["id"] for r in subset if r["condition"] == "intact")
            diffs = np.array([by_id[(i, "intact")] - by_id[(i, "deranged")] for i in ids])
            assert all(a[:-1] == b[:-1] for a, b in zip(ids[::2], ids[1::2]))
            per_subject = diffs.reshape(-1, 2).mean(axis=1)
            rng = np.random.default_rng(692 if family == "category" else 693)
            draws = rng.integers(len(per_subject), size=(10000, len(per_subject)))
            boot = per_subject[draws].mean(axis=1)
            totals.append(boot)
            out["intact_minus_deranged"] = {"estimate": float(per_subject.mean()),
                                              "ci95": np.quantile(boot, [.025, .975]).tolist()}
        results[family] = out
    results["mean_accuracy"] = {
        arm: sum(results[f][arm]["exact"] / results[f][arm]["n"] for f in ("category", "code")) / 2
        for arm in results["category"] if arm != "intact_minus_deranged"
    }
    if totals:
        results["mean_intact_minus_deranged"] = {
            "estimate": sum(results[f]["intact_minus_deranged"]["estimate"] for f in ("category", "code")) / 2,
            "ci95": np.quantile(np.mean(totals, axis=0), [.025, .975]).tolist(),
        }
    return results


def cached_vectors(rows, out, arms, device):
    output = {}
    for arm in arms:
        encoder = Encoder(arm, device=device)
        statements = [r["statement"] for r in rows]
        vectors = encoder.encode(statements).clone()
        alone = encoder.encode(statements[:1])
        pad_check = float((alone - vectors[:1]).abs().max())
        if not torch.allclose(alone, vectors[:1], rtol=2e-3, atol=1e-4):
            raise RuntimeError(f"{arm} padding changed encoder vectors by {pad_check}")
        token_counts = [len(tokens) for tokens in encoder.tokenizer(statements, truncation=False).input_ids]
        print(f"{arm} cached {len(vectors)} vectors", flush=True)
        torch.save({"ids": [r["id"] for r in rows], "vectors": vectors}, out / f"{arm}-vectors.pt")
        output[arm] = {"shape": list(vectors.shape), "dtype": str(vectors.dtype),
                       "padding_check_max_abs_delta": pad_check, "max_tokens": max(token_counts),
                       "truncated": 0}
        del encoder
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    return output


def reload_check(reader, out, arm, rows):
    cache = torch.load(out / f"{arm}-vectors.pt", weights_only=True)
    assert cache["ids"] == [r["id"] for r in rows]
    vectors = cache["vectors"].to(reader.device)
    projector = Projector(vectors.shape[-1], reader.embeddings.embedding_dim).to(reader.device)
    projector.load_checkpoint(out / f"{arm}-projector.pt")
    preds = reader.predict(rows, "latent", projector, vectors)
    return [r["generated_ids"] for r in preds]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if "--gate-0b" in sys.argv:
        from .reader_gate import main as gate_main
        return gate_main()
    parser.add_argument("--stage", choices=("p0", "e2"), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--p0", type=Path, default=Path("results/p0"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--decoder", choices=("qwen", "qwen17"),
                        help="qwen = Qwen3-0.6B, qwen17 = Qwen3-1.7B. E2 inherits the calibrated decoder.")
    parser.add_argument("--conditioning", choices=("identity", "center-rms"))
    parser.add_argument("--verify-reload", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    stage = args.stage
    out = args.out or Path("results") / stage
    if args.verify_reload:
        rows = facts("p0")
        run = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        reader = Reader(args.device, run.get("decoder_alias", "qwen"))
        for arm in ARMS:
            summary = run["arms"][arm]
            last = out / f"{arm}-step{summary['updates']}.jsonl"
            pred_ids = [json.loads(line)["generated_ids"] for line in last.read_text(encoding="utf-8").splitlines()]
            summary["reload_predictions_identical"] = pred_ids == reload_check(reader, out, arm, rows)
            summary["passed"] &= summary["reload_predictions_identical"]
        run["reload_source_sha256"] = digest(Path(__file__))
        write_json(out / "summary.json", run)
        return
    if (out / "manifest.json").exists() or (out / "facts.jsonl").exists():
        parser.error("Output contains a previous run. Choose a fresh --out directory.")
    conditioning = args.conditioning or "identity"
    decoder = args.decoder or "qwen"
    if stage == "e2":
        p0 = json.loads((args.p0 / "summary.json").read_text(encoding="utf-8"))
        p0_manifest = json.loads((args.p0 / "manifest.json").read_text(encoding="utf-8"))
        calibrated = p0_manifest.get("conditioning", "identity")
        decoder = p0_manifest.get("decoder_alias", "qwen")
        if args.decoder is not None and args.decoder != decoder:
            parser.error("E2 must use the decoder from its qualifying P0 run.")
        if args.conditioning is not None and args.conditioning != calibrated:
            raise SystemExit("E2 conditioning must match the qualifying P0 run.")
        conditioning = calibrated
        arms = tuple(arm for arm in ARMS if p0["arms"][arm].get("passed")
                     and p0["arms"][arm].get("reload_predictions_identical"))
        if not arms:
            raise SystemExit("Neither representation passed the complete P0 check.")
    else:
        arms = ARMS
    out.mkdir(parents=True, exist_ok=True)
    rows = facts(stage)
    train_rows = [r for r in rows if r["split"] != "evaluation"]
    eval_rows = [r for r in rows if r["split"] == "evaluation"] if stage == "e2" else rows
    write_rows(out / "facts.jsonl", rows)
    manifest = {
        "command": ["python", "-m", "pcl.reader", *sys.argv[1:]], "stage": stage,
        "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
        "source_sha256": {p.name: digest(p) for p in map(Path, [__file__, "pcl/models.py"])},
        "facts_sha256": digest(out / "facts.jsonl"), "optimizer_seed": SEED,
        "generator_seed": 7051 if stage == "p0" else 7251, "derangement_seed": 7731,
        "train_facts": len(train_rows), "evaluation_facts": len(eval_rows),
        "decoder_alias": decoder, "checkpoints": {a: checkpoint_identity(a) for a in (*arms, decoder)},
        "pooling": {"jepa": "last-layer CLS, raw", "mpnet": "attention-mask mean, L2-normalized"},
        "conditioning": conditioning,
        "conditioning_rule": "none" if conditioning == "identity" else
            "Training-only mean subtraction and shared RMS rescaling to 0.25; saved in projector",
        "projector": "768 -> 256 -> 8 x decoder width; GELU; PyTorch default Linear initialization",
        "prompt": "Qwen chat template, thinking disabled, evidence first; same questions and instructions",
        "mask": "left padding masked; eight evidence slots included; positions count nonpadding tokens",
        "labels": "mask padding and all prompt tokens; supervise context-tokenized answer and im_end",
        "optimizer": {"class": "AdamW", "lr": 0.001, "weight_decay": 0.01, "effective_batch": 8},
        "updates_max": 100 if stage == "p0" else 200,
        "max_new_tokens": MAX_NEW, "generation": "greedy, KV cache; exact after strip",
        "skipped_arms": sorted(set(ARMS) - set(arms)),
        "qualifying_p0_path": args.p0.as_posix() if stage == "e2" else None,
        "decisions": [
            "Use synthetic color labels and four-digit code strings, with independent P0 and E2 subjects.",
            "No E2 validation split because optimization and final checkpoint are fixed.",
            "Evaluation questions use held-out templates, identical between versions.",
        ],
    }
    write_json(out / "manifest.json", manifest)
    manifest["vectors"] = cached_vectors(rows, out, arms, args.device)
    sha_before = time.perf_counter()
    reader = Reader(args.device, decoder)
    identity = reader.fingerprint()
    manifest["decoder_dtype"] = str(reader.dtype)
    manifest["decoder_sha256_before"] = identity
    manifest["fingerprint_load_seconds"] = time.perf_counter() - sha_before
    write_json(out / "manifest.json", manifest)
    trained = {}
    if stage == "e2":
        for arm in arms:
            cache = torch.load(out / f"{arm}-vectors.pt", weights_only=True)
            assert cache["ids"] == [r["id"] for r in rows]
            vectors = cache["vectors"].to(reader.device)
            trained[arm] = train(reader, vectors[:len(train_rows)], train_rows, out, arm, stage, conditioning)
    text = reader.predict(eval_rows, "text")
    write_rows(out / "text-predictions.jsonl", text)
    empty = reader.predict(eval_rows, "empty")
    write_rows(out / "empty-predictions.jsonl", empty)
    summary = {"stage": stage, "decoder_alias": decoder, "arms": {}, "text_exact": sum(r["correct"] for r in text),
               "empty_exact": sum(r["correct"] for r in empty), "control_n": len(eval_rows)}
    print(f"{stage} text {summary['text_exact']}/{len(eval_rows)}, empty {summary['empty_exact']}/{len(eval_rows)}", flush=True)
    if stage == "e2":
        summary["controls"] = metrics(text + empty)
    for arm in arms:
        cache_path = out / f"{arm}-vectors.pt"
        cache = torch.load(cache_path, weights_only=True)
        vectors = cache["vectors"].to(reader.device)
        assert cache["ids"] == [r["id"] for r in rows]
        projector, info = (trained[arm] if stage == "e2" else
                           train(reader, vectors[:len(train_rows)], train_rows, out, arm, stage, conditioning))
        info["projector_sha256"] = digest(out / f"{arm}-projector.pt")
        if stage == "p0":
            idx = derange(rows, random.Random(7731))
            shuf = reader.predict(rows, "latent", projector, vectors[idx])
            write_rows(out / f"{arm}-deranged.jsonl",
                       [{**r, "vector_id": rows[i]["id"]} for r, i in zip(shuf, idx)])
            info["shuffle_changes_all_vectors"] = bool(((vectors[idx] - vectors).abs().amax(dim=1) > 0).all())
            info["deranged_exact"] = sum(r["correct"] for r in shuf)
            info["passed"] = (info["evaluation_history"][-1]["exact"] >= 29 and summary["text_exact"] >= 25
                              and info["decoder_gradients_absent"] and info["nonzero_projector_gradient"]
                              and info["shuffle_changes_all_vectors"])
        else:
            preds = evaluate(reader, projector, eval_rows, vectors[len(train_rows):], out, arm)
            info["evaluation"] = metrics(preds)
        summary["arms"][arm] = info
        write_json(out / "summary.json", summary)
    summary["decoder_sha256_after"] = reader.fingerprint()
    summary["decoder_unchanged"] = identity == summary["decoder_sha256_after"]
    if stage == "p0":
        for info in summary["arms"].values():
            info["passed"] &= summary["decoder_unchanged"]
    results_paths = sorted(p for p in out.iterdir() if p.suffix in (".pt", ".jsonl"))
    summary["artifact_sha256"] = {p.name: digest(p) for p in results_paths}
    write_json(out / "summary.json", summary)
    if stage == "p0":
        import subprocess
        del reader, projector, vectors
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
        subprocess.run([sys.executable, "-m", "pcl.reader", "--stage", "p0", "--out", str(out),
                        "--device", args.device, "--verify-reload"], check=True)


if __name__ == "__main__":
    main()
