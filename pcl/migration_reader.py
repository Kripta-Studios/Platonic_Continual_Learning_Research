"""Phase 2 Track B, frozen direct readout of post-switch color payloads."""

import argparse
import gzip
import json
import random
from pathlib import Path

import torch
from torch.nn.functional import normalize

from .alignment import fit
from .geometry import Whitening
from .models import Encoder
from .protocol import SEEDS
from .reader import Projector, Reader, digest, write_json


def load(name):
    with gzip.open(Path("results/frozen_stream") / (name + ".jsonl.gz"), "rt") as source:
        return [json.loads(line) for line in source]


def run(out):
    events = {e["event_id"]: e for e in load("events") if e["relation"] == "color" and e["value"]}
    legacy = [
        q["evidence_id"]
        for q in load("questions")
        if q["evidence_id"] in events and events[q["evidence_id"]]["valid_from"] > 6000
    ]
    assert len(legacy) == 40
    excluded = {events[i]["subject"] for i in legacy}
    extra = {
        e["subject"]: i
        for i, e in events.items()
        if e["valid_from"] > 6000 and e["subject"] not in excluded
    }
    evaluation = legacy + random.Random(7051).sample(sorted(extra.values()), 256)
    excluded.update(events[i]["subject"] for i in evaluation)
    pool = {
        e["subject"]: i
        for i, e in events.items()
        if e["valid_from"] <= 6000 and e["subject"] not in excluded
    }
    calibration = random.Random(17021).sample(sorted(pool.values()), 512)
    rows = [
        {
            "id": i,
            "statement": f"The color of unit {events[i]['subject']} is {events[i]['value']}.",
            "question": f"Which color is recorded for unit {events[i]['subject']}?",
            "answer": events[i]["value"],
        }
        for i in calibration + evaluation
    ]
    values = {}
    for arm in ("jepa", "mpnet"):
        enc = Encoder(arm)
        values[arm] = enc.encode([r["statement"] for r in rows]).bfloat16().float()
        del enc
    reader = Reader("cuda")
    before = reader.fingerprint()
    path = Path("results/e2/mpnet-projector.pt")
    projector = Projector(768, reader.embeddings.embedding_dim).cuda()
    projector.load_checkpoint(path)
    projector.eval().requires_grad_(False)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    with gzip.open(out / "reader-paired.jsonl.gz", "wt", encoding="utf-8") as log:
        for seed in SEEDS:
            ids = torch.randperm(512, generator=torch.Generator().manual_seed(seed))[:300]
            sx, sy = [Whitening.fit(values[k][ids], 64, 0.1) for k in ("jepa", "mpnet")]
            mapped = fit(
                sx.transform(values["jepa"][ids]), sy.transform(values["mpnet"][ids]), "procrustes"
            )
            vec = normalize(sy.inverse(mapped(sx.transform(values["jepa"][512:]))).float())
            arms = {"migrated": vec, "shuffled": vec.roll(1, 0)}
            if seed == SEEDS[0]:
                arms["native"] = values["mpnet"][512:]
            for arm, vectors in arms.items():
                pred = reader.predict(rows[512:], "latent", projector, vectors.cuda())
                for i, r in enumerate(pred):
                    log.write(
                        json.dumps(
                            dict(**r, seed=seed, arm=arm, panel="legacy" if i < 40 else "heldout")
                        )
                        + "\n"
                    )
                report[f"{arm}/{seed}"] = [
                    sum(r["correct"] for r in part) for part in (pred[:40], pred[40:])
                ]
    assert before == reader.fingerprint()
    write_json(
        out / "reader.json",
        {
            "counts": report,
            "denominators": [40, 256],
            "decoder_sha256": before,
            "projector_sha256": digest(path),
        },
    )


MATERIALS = "steel copper glass cotton silk wool linen leather bronze brass rubber wood stone clay paper iron".split()
ROLES = (
    "teacher nurse chef pilot baker clerk lawyer judge actor singer writer coach farmer "
    "miner sailor guard doctor driver painter tailor dancer sculptor poet cook"
).split()

WORDINGS = {
    "materials": (
        "The material of unit {s} is {v}.",
        "Unit {s} is made of {v}.",
        "{v} was used to make {s}.",
        "Inspection of {s} identified {v} as its substance.",
        "The substance selected for {s} was {v}.",
    ),
    "roles": (
        "The occupation of {s} is {v}.",
        "{s} works as a {v}.",
        "The role assigned to {s} is {v}.",
        "Personnel records list {s} as a {v}.",
        "Employment records give {v} as the profession of {s}.",
    ),
}


def attribute_rows(split, count, families=("materials", "roles")):
    patterns = range(3) if split == "Cal" else range(3, 5)
    rows = []
    for family in families:
        classes = MATERIALS if family == "materials" else ROLES
        labels = [classes[i % len(classes)] for i in range(count)]
        random.Random(f"{split}-{family}").shuffle(labels)
        for i, value in enumerate(labels):
            subject = f"{split}-{family[0]}{i:05}"
            question = (
                f"Which material was used for {subject}?"
                if family == "materials"
                else f"What profession does {subject} have?"
            )
            for pattern in patterns:
                rows.append(
                    dict(
                        id=f"{subject}/{pattern}",
                        item=subject,
                        pair_id=subject,
                        subject=subject,
                        family=family,
                        wording=pattern,
                        question=question,
                        answer=value,
                        statement=WORDINGS[family][pattern].format(s=subject, v=value),
                    )
                )
    return rows


def eligible_directions(cells):
    groups = {}
    for c in cells:
        if c["anchors"] == 300 and c["method"] == "zero_prior_ridge" and c["metric"] == "csls":
            groups.setdefault((c["source"], c["target"]), {})[c["corpus"]] = c["r1"]
    return sorted(
        key
        for key, scores in groups.items()
        if key[0] in ("mpnet", "minilm", "jepa")
        and key[1] in ("mpnet", "minilm")
        and scores.keys() >= {"paws", "factual"}
        and min(scores.values()) >= 0.70
    )


def module_sha256(module):
    import hashlib

    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def run_phase3(out, track_a, work):
    from .reader import checkpoint_identity, derange, train
    from .hardware import vram_cap
    import gc

    directions = eligible_directions(json.loads(track_a.read_bytes())["cells"])
    out.mkdir(parents=True, exist_ok=True)
    report = {"directions": directions, "seeds": SEEDS, "projectors": {}, "ood": {}}
    summary = out / "reader-v3.json"
    if not directions:
        write_json(summary, {**report, "status": "Track A below pre-gate"})
        return
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(vram_cap("qwen"), .95 * free) / total)
    train_rows = attribute_rows("Cal", 256)
    test = attribute_rows("Test", 256)
    # One bank for each held-out wording. Each contains both attribute families.
    extra = [r for r in attribute_rows("Bank", 4744) if r["wording"] == 3]
    arms = sorted(set(a for pair in directions for a in pair))
    vectors, queries, fillers = {}, {}, {}
    encoder_hashes = {}
    for arm in arms:
        enc = Encoder(arm)
        if any(p.requires_grad for p in enc.model.parameters()):
            raise ValueError("Track B requires frozen encoders")
        encoder_hashes[arm] = module_sha256(enc.model)
        vectors[arm] = enc.encode([r["statement"] for r in train_rows + test])
        queries[arm] = enc.encode([r["question"] for r in test])
        fillers[arm] = enc.encode([r["statement"] for r in extra])
        if module_sha256(enc.model) != encoder_hashes[arm]:
            raise ValueError("Frozen encoder changed during inference")
        del enc
        gc.collect()
        torch.cuda.empty_cache()
    reader = Reader("cuda", "qwen")
    before = reader.fingerprint()
    report.update(
        decoder_sha256=before,
        encoder_sha256=encoder_hashes,
        encoder_sha256_after=encoder_hashes,
        frozen_trainable_parameters=0,
    )
    if any(p.requires_grad for p in reader.decoder.parameters()):
        raise ValueError("Decoder must be frozen")
    prefix = len(train_rows)
    models = {}
    projectors = {}

    def record(log, rows, arm, seed, direction, anchors, donors=None):
        for i, r in enumerate(rows):
            r = {
                **r,
                "seed": seed,
                "arm": arm,
                "direction": direction,
                "anchors": anchors,
                "correct": r["completion"].strip().casefold() == r["answer"].strip().casefold(),
            }
            if donors is not None:
                r["retrieved_id"] = donors[i]["id"]
            log.write(json.dumps(r) + "\n")

    with gzip.open(out / "reader-v3-paired.jsonl.gz", "wt", encoding="utf-8") as log:
        for dst in sorted({d for _, d in directions}):
            for seed in SEEDS:
                path = work / f"{dst}-{seed}"
                path.mkdir(parents=True, exist_ok=True)
                model, _ = train(
                    reader,
                    vectors[dst][:prefix].cuda(),
                    train_rows,
                    path,
                    dst,
                    "phase3",
                    "center-rms",
                    seed=seed,
                )
                model.eval().requires_grad_(False)
                models[dst, seed] = model
                weights = path / f"{dst}-projector.pt"
                projectors[weights] = digest(weights)
                native = reader.predict(
                    test, "latent", model, vectors[dst][prefix:].cuda(), batch_size=8
                )
                record(log, native, "native", seed, dst, 0)
                for family in WORDINGS:
                    for pattern in (3, 4):
                        panel = [
                            r for r in native if (r["family"], r["wording"]) == (family, pattern)
                        ]
                        acc = sum(
                            r["completion"].strip().casefold() == r["answer"] for r in panel
                        ) / len(panel)
                        report["ood"][f"{dst}/{seed}/{family}/{pattern}"] = acc
                        if acc < 0.85:
                            if reader.fingerprint() != before:
                                raise ValueError("Frozen decoder changed")
                            write_json(
                                summary,
                                {
                                    **report,
                                    "decoder_sha256_after": before,
                                    "projectors": {str(p): h for p, h in projectors.items()},
                                    "status": "native OOD below pre-gate",
                                },
                            )
                            return
        for src, dst in directions:
            for seed in SEEDS:
                model = models[dst, seed]
                perm = torch.randperm(512, generator=torch.Generator().manual_seed(seed)) * 3
                for n in (50, 300):
                    anchors = perm[:n]
                    mapping = fit(vectors[src][anchors], vectors[dst][anchors], "ridge")
                    for pattern in (3, 4):
                        ids = [i for i, row in enumerate(test) if row["wording"] == pattern]
                        rows = [test[i] for i in ids]
                        bank_rows = rows + extra
                        bank = normalize(
                            torch.cat([vectors[dst][[prefix + i for i in ids]], fillers[dst]])
                        )
                        mapped = normalize(mapping(queries[src][ids]).float())
                        ref = normalize(mapping(vectors[src][perm]).float())
                        bias = (bank @ ref.T).topk(10).values.mean(1)
                        top = (2 * mapped @ bank.T - bias).argmax(1)
                        retrieved = [bank_rows[i] for i in top.tolist()]
                        oracle = normalize(mapping(vectors[src][[prefix + i for i in ids]]).float())
                        direction = f"{src}-{dst}"
                        for family in WORDINGS:
                            subset = [i for i, row in enumerate(rows) if row["family"] == family]
                            group = [rows[i] for i in subset]
                            donors = derange(group, random.Random(seed))
                            for arm, vec in (
                                ("oracle", oracle[subset]),
                                ("coupled", bank[top[subset]]),
                                ("deranged", oracle[[subset[i] for i in donors]]),
                            ):
                                pred = reader.predict(
                                    group, "latent", model, vec.cuda(), batch_size=8
                                )
                                record(
                                    log,
                                    pred,
                                    arm,
                                    seed,
                                    direction,
                                    n,
                                    [retrieved[i] for i in subset] if arm == "coupled" else None,
                                )
                            retrieved_subset = [retrieved[i] for i in subset]
                            text_rows = [
                                dict(r, statement=donor["statement"])
                                for r, donor in zip(group, retrieved_subset)
                            ]
                            record(
                                log,
                                reader.predict(text_rows, "text"),
                                "text",
                                seed,
                                direction,
                                n,
                                retrieved_subset,
                            )
                            record(log, reader.predict(group, "empty"), "empty", seed, direction, n)
    if reader.fingerprint() != before or any(digest(p) != h for p, h in projectors.items()):
        raise ValueError("Frozen reader or projector changed during inference")
    report.update(
        decoder_sha256=before,
        decoder_sha256_after=before,
        checkpoints={arm: checkpoint_identity(arm) for arm in [*arms, "qwen"]},
        projectors={str(p): h for p, h in projectors.items()},
        status="evaluated",
    )
    write_json(summary, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(4)
    p.add_argument("--phase3", action="store_true")
    p.add_argument("--families", nargs="+", default=["materials", "roles"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--coupled", action="store_true")
    p.add_argument("--track-a", type=Path)
    p.add_argument("--work", type=Path, default=Path("runs/phase3-reader"))
    args = p.parse_args()
    if args.phase3:
        from scripts.verify_phase3 import require_stage_zero
        locked_folder = require_stage_zero(args.out)
        if (
            ",".join(args.families).split(",") != ["materials", "roles"]
            or tuple(args.seeds) != SEEDS
        ):
            p.error("Track B requires both families and all three protocol seeds")
        run_phase3(args.out, args.track_a or locked_folder / "migration-v3.json", args.work)
    else:
        run(args.out)
