"""Query-blind local extraction of sourced claims with frozen Qwen3-1.7B."""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import torch

from .belief_store import Claim
from .models import Encoder
from .reader import Reader
from .support_gate import scores


EXTRACT = """Extract factual changes from the current turn. Resolve references using only
the preceding context. Return a JSON array, each object with subject, relation, value,
op ("assert" or "retract"), valid_hint (integer time or null), evidence_span (verbatim
substring of current turn), confidence (number between 0 and 1). Use concise consistent
relation names. For an explicit alternate name use relation "alias", subject the alternate
name and value the canonical name. If no claim is supported return []."""
PLAN = """Translate the question into a JSON object with operator (lookup, temporal_as_of,
multi_hop, count, compare or abstain_check), subject, relation, argument (second entity
for compare or second relation for multi_hop), valid (integer as-of time or null).
Use relations from the inventory. Return only JSON."""


class FrozenLanguageModel:
    def __init__(self, device):
        self.reader = Reader(device, decoder="qwen17")
        self.encoder = Encoder("mpnet", device="cpu", max_length=512)

    @torch.inference_mode()
    def vector(self, text):
        # Longer raw turns may exceed one MPNet context. Keep all tokens by
        # combining the pooled states of consecutive, non-overlapping chunks.
        batch = self.encoder.tokenizer(
            text,
            truncation=True,
            max_length=512,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="pt",
        )
        batch.pop("overflow_to_sample_mapping", None)
        states = self.encoder.model(**batch).last_hidden_state
        pooled = (states * batch.attention_mask.unsqueeze(-1)).sum(dim=(0, 1))
        return torch.nn.functional.normalize(pooled, dim=0).float().cpu().numpy()

    @torch.inference_mode()
    def complete(self, prompt):
        reader = self.reader
        text = reader.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = reader.tokenizer(
            text, add_special_tokens=False, return_tensors="pt"
        ).to(reader.device)
        output = reader.decoder.generate(
            **inputs,
            max_new_tokens=384,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        if (
            reader.device.type == "cuda"
            and torch.cuda.max_memory_reserved() > 7.5 * 2**30
        ):
            raise RuntimeError("Frozen extractor exceeded the 7.5 GiB VRAM envelope")
        start = inputs.input_ids.shape[1]
        tokens = output.sequences[0, start:]
        logp = reader.decoder.compute_transition_scores(
            output.sequences, output.scores, normalize_logits=True
        )[0]
        return reader.tokenizer.decode(tokens, skip_special_tokens=True), float(
            logp.mean()
        )

    def ground(self, claim, turn):
        row = dict(
            question="What fact is supported by this turn?",
            statement=turn,
            answer=claim,
        )
        contextual = (
            scores(self.reader, [row], "text")[0]
            - scores(self.reader, [row], "empty")[0]
        )
        return float(np.dot(self.vector(claim), self.vector(turn))) + contextual

    def plan(self, question, relations):
        raw, _ = self.complete(
            f"{PLAN}\nRelations: {json.dumps(sorted(relations))}\nQuestion: {question}"
        )
        return json.loads(raw)


def parse_turn(raw, text):
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError("Expected an array of claims")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid claim")
        for field in ("subject", "relation", "evidence_span"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Missing {field}")
        if row["evidence_span"] not in text or row.get("op") not in {
            "assert",
            "retract",
        }:
            raise ValueError("Unsourced or unsupported claim")
        if row["op"] == "assert" and not (
            isinstance(row.get("value"), str) and row["value"].strip()
        ):
            raise ValueError("Assertion without a value")
        if row["valid_hint"] is not None and type(row["valid_hint"]) is not int:
            raise ValueError("Invalid effective time")
        if type(row["confidence"]) not in (int, float) or not 0 < row["confidence"] < 1:
            raise ValueError("Invalid confidence")
    return rows


class NaturalExtractor:
    def __init__(self, model, linker, store):
        self.model, self.linker, self.store = model, linker, store
        self.history = []
        self.failed = self.total = 0

    @property
    def extract_fail_rate(self):
        return self.failed / self.total if self.total else 0.0

    def ingest(self, text, observed):
        if self.history and observed <= self.history[-1][0]:
            raise ValueError("Turn indices must strictly increase")
        context = "\n".join(s for _, s in self.history[-3:])
        self.history.append((observed, text))
        self.total += 1
        raw, logp = self.model.complete(
            f"{EXTRACT}\nPrior context: {context}\nCurrent turn: {text}"
        )
        if not math.isfinite(logp) or logp > 0:
            raise ValueError("Invalid extraction log probability")
        try:
            rows = parse_turn(raw, text)
        except (ValueError, KeyError, TypeError):
            self.failed += 1
            rows = []
        if not rows:
            entities = self.linker.mentions(text, observed)
            if not entities:
                entities = self.linker.mentions(context, observed)
            self.store.mark_gap(observed, observed, entities, text)
            return []
        claims = []
        for i, row in enumerate(rows):
            subject = self.linker.resolve(row["subject"], text, observed)
            value = (
                self.linker.resolve(row["value"], text, observed)
                if row["op"] == "assert"
                else None
            )
            relation = row["relation"].strip().casefold()
            statement = json.dumps(
                [subject, relation, value, row["op"]], ensure_ascii=False
            )
            grounding = self.model.ground(statement, context + "\n" + text)
            probability = max(1e-12, row["confidence"] * math.exp(logp))
            claim = Claim(
                f"{observed}/{i}",
                subject,
                relation,
                value,
                observed if row["valid_hint"] is None else row["valid_hint"],
                observed,
                text,
                probability,
                grounding=grounding,
                evidence_span=row["evidence_span"],
                extraction_logprob=logp,
            )
            self.store.add(claim)
            claims.append(claim)
            if (
                math.log(probability / (1 - probability)) + grounding
                <= self.store.tau_overwrite
            ):
                self.store.mark_gap(observed, claim.valid, [subject], text)
                continue
            if relation in {"alias", "also_known_as", "role_holder"} and value:
                self.linker.remember(value, text, observed)
                self.linker.alias(row["subject"], value, observed)
            else:
                self.linker.remember(subject, text, observed)
                if value:
                    self.linker.remember(value, text, observed)
        return claims


def run_from_stream(stream, out, device):
    from .stream_v3 import evaluate_extractor, temporal_reports
    from .reader import write_json
    from scripts.verify_phase3 import require_stage_zero

    require_stage_zero(stream.parent)
    temp, _ = temporal_reports(stream.parent)
    out.mkdir(parents=True, exist_ok=True)
    if not temp["pass"]:
        write_json(out / "extract-v3.json", {"pass": False, "status": "blocked_by_G-TEMP-v3"})
        return
    with gzip.open(stream, "rt", encoding="utf-8") as source:
        evaluate_extractor((json.loads(line) for line in source), FrozenLanguageModel(device),
                           out, stream.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_from_stream(args.stream, args.out, args.device)


if __name__ == "__main__":
    main()
