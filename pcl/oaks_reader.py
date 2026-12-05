"""Generate OAKS pilot answers from the label-free panel and released fact records."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import platform
import statistics
import time

import torch
import transformers

from pcl.models import Encoder
from pcl.oaks_pilot import ROOT, PROTOCOL, digest, facts, load_worlds, read, save, score
from pcl.reader import MARK, Projector, Reader, checkpoint_identity


FROZEN_MANIFEST = "27f4427dd450a3b94b8076f37ad0b8898582e280d63d486fc21903d6701420d0"
BRIDGE = Path("results/e2/mpnet-projector.pt")
INSTRUCTION = ("Facts are in chronological order. Answer the question at the end of the facts. "
               "Use only those facts. Return only the short answer, such as a name or number. "
               "If the answer is unknown, reply Unknown.")


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def elapsed(start, device):
    synchronize(device)
    return time.perf_counter() - start


def ingest(records, device, work):
    """Encode and persist each released statement independently of any question."""
    work.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    encoder = Encoder("mpnet", device=device)
    load_s = elapsed(start, device)
    start = time.perf_counter()
    keys = list(records)
    matrix = encoder.encode([records[k]["text"] for k in keys], batch_size=32).bfloat16()
    file = work/"oaks-mpnet.pt"
    torch.save({"ids":keys, "vectors":matrix}, file)
    write_s = elapsed(start, device)
    del encoder, matrix
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    start = time.perf_counter()
    reopened = torch.load(file, map_location="cpu", weights_only=True)
    vectors = dict(zip(reopened["ids"], reopened["vectors"], strict=True))
    reload_s = elapsed(start, device)
    return vectors, dict(encoder_load_s=load_s, encode_and_persist_s=write_s, reopen_s=reload_s,
                         file_bytes=file.stat().st_size, sha256=digest(file), records=len(keys),
                         bfloat16_payload_bytes=len(keys)*768*2)


def build_input(tokenizer, panel_row, arm, records, prompt_variant):
    chosen = panel_row["ids"] if arm != "empty" else []
    ordered = sorted(chosen, key=lambda k:(records[k]["tick"], records[k]["index"]))
    soft_ids = []
    lines = []
    for key in ordered:
        record = records[key]
        assert record["tick"] <= panel_row["tick"] and key.startswith(panel_row["stream"]+"/")
        if arm == "text" or (arm == "hybrid" and key == chosen[0]):
            payload = record["text"]
            if MARK in payload:
                raise ValueError("Reserved marker found in text input")
        else:
            payload = MARK
            soft_ids.append(key)
        lines.append(f"[{record['tick']}.{record['index']}] {payload}")
    question = panel_row["question"]
    if prompt_variant == "original":
        body = INSTRUCTION + "\nFacts:\n" + "\n".join(lines) + "\nQuestion: " + question
        messages = [dict(role="user",content=body)]
    else:
        body = "Evidence: " + "\n".join(lines) + "\nQuestion: " + question + "\n" + E2_INSTRUCTION
        messages = []
        if prompt_variant == "demonstrations":
            for content, answer in DEMOS:
                messages.extend([dict(role="user",content=content+"\n"+E2_INSTRUCTION),
                                 dict(role="assistant",content=answer)])
        messages.append(dict(role="user",content=body))
    prompt = tokenizer.apply_chat_template(messages,tokenize=False,
                                            add_generation_prompt=True,enable_thinking=False)
    segments = [tokenizer.encode(part,add_special_tokens=False) for part in prompt.split(MARK)]
    assert len(segments) == len(soft_ids)+1
    return segments, soft_ids


@torch.inference_mode()
def decode(reader, row, arm, records, vectors, bridge, prompt_variant="original"):
    segments, soft_ids = build_input(reader.tokenizer, row, arm, records,prompt_variant)
    fragments = []
    for i, segment in enumerate(segments):
        ids = torch.tensor(segment, device=reader.device, dtype=torch.long)
        fragments.append(reader.embeddings(ids))
        if i < len(soft_ids):
            v = vectors[soft_ids[i]].to(reader.device, dtype=torch.float32)
            fragments.append(bridge(v.unsqueeze(0))[0].to(reader.dtype))
    embeddings = torch.cat(fragments).unsqueeze(0)
    mask = torch.ones(embeddings.shape[:2], dtype=torch.long, device=reader.device)
    tokens = reader.decoder.generate(inputs_embeds=embeddings, attention_mask=mask, do_sample=False,
                                     max_new_tokens=20, use_cache=True, pad_token_id=reader.pad)[0].tolist()
    stop = next((i for i,t in enumerate(tokens) if t in reader.stops), None)
    return dict(completion=reader.tokenizer.decode(tokens[:stop],skip_special_tokens=False),
                generated_ids=tokens, truncated=stop is None, input_tokens=embeddings.shape[1],
                latent_ids=soft_ids)


E2_INSTRUCTION = "Reply with only the exact answer from the evidence. Do not add punctuation or explanation."
DEMOS = (
    ("Evidence: [2.0] Lina moved to the Silver Mill.\nQuestion: Where is Lina?", "Silver Mill"),
    ("Evidence: [1.0] Remy visited the lake.\n[3.0] Remy visited the lake.\n"
     "Question: How many times did Remy visit the lake?", "2"),
)


def run(phase, source, out, work, device, amended=False):
    assert digest(out/"manifest.json") == FROZEN_MANIFEST
    manifest = read(out/"manifest.json")
    assert manifest["protocol"] == digest(PROTOCOL)
    if phase == "test":
        gate = read(out/("amendment-selection.json" if amended else "dev-scores.json"))
        if not gate["passed"] or gate["manifest_sha256"] != FROZEN_MANIFEST:
            raise RuntimeError("The frozen readability gate must pass before test generation")
    variant = gate["selected"] if amended and phase == "test" else "original"
    start = time.perf_counter()
    worlds = load_worlds(source)
    # Discard answer dictionaries before presenting any inputs to the neural code.
    records = {r["id"]:r for bid in manifest[phase+"_streams"] for r in facts(worlds[bid])}
    del worlds
    unpack_s = time.perf_counter() - start
    rows = manifest[phase]
    arms = ["text"] if phase == "dev" else ["text","latent","hybrid","empty"]
    vectors = {}
    ingest_cost = {}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if phase == "test":
        vectors, ingest_cost = ingest(records,device,work)
    start = time.perf_counter()
    reader = Reader(device)
    bridge = Projector(768,reader.embeddings.embedding_dim)
    bridge.load_checkpoint(BRIDGE)
    bridge = bridge.to(device).eval().requires_grad_(False)
    startup = elapsed(start, device)
    h0 = reader.fingerprint()
    # Warm each representation on a separate development-only prompt before timing.
    warm_row = dict(qid="warm",tick=0,stream="warm",question="Where is Alex?",ids=["warm/0/0","warm/0/1"])
    warm_records = {"warm/0/0":dict(text="Alex went to the park.",tick=0,index=0),
                    "warm/0/1":dict(text="Alex went to the shop.",tick=0,index=1)}
    warm_vectors = {k:torch.zeros(768) for k in warm_records}
    for arm in arms:
        decode(reader,warm_row,arm,warm_records,warm_vectors,bridge,variant)
    synchronize(device)
    trace = out/f"{phase}-raw.jsonl"
    output = []
    with trace.open("w",encoding="utf-8") as file:
        for i,row in enumerate(rows):
            # Balance order effects across conditions. Every latency is batch one.
            for arm in arms[i%len(arms):]+arms[:i%len(arms)]:
                synchronize(device)
                start = time.perf_counter()
                pred = decode(reader,row,arm,records,vectors,bridge,variant)
                timing = elapsed(start,device)
                pred.update(arm=arm,qid=row["qid"],tick=row["tick"],
                            ids=[] if arm=="empty" else row["ids"],read_s=timing)
                output.append(pred)
                file.write(json.dumps(pred, ensure_ascii=False)+"\n")
            file.flush()
            if i%16 == 15:
                print(f"{phase}: {i+1}/{len(rows)}",flush=True)
    h1 = reader.fingerprint()
    assert h0 == h1
    retrieval_costs = read(out/"retrieval-timings.json")["test_seconds_in_manifest_order"]
    stats = {}
    for arm in arms:
        lane = [p for p in output if p["arm"]==arm]
        # Retrieval is independently CPU-measured and common to all nonempty lanes.
        times = [p["read_s"]+(retrieval_costs[i] if phase=="test" and arm!="empty" else 0)
                 for i,p in enumerate(lane)]
        amortize = 0 if arm == "empty" else unpack_s/len(lane)
        if arm in ("latent","hybrid"):
            amortize += ingest_cost["encode_and_persist_s"]/len(lane)
        stats[arm] = dict(n=len(lane), mean_retrieval_plus_read_s=statistics.mean(times),
                          median_s=statistics.median(times), p95_s=sorted(times)[(95*len(times)+99)//100-1],
                          amortized_mean_s=statistics.mean(times)+amortize,
                          sum_input_tokens=sum(x["input_tokens"] for x in lane),
                          generated_tokens=sum(len(x["generated_ids"]) for x in lane))
    costs = dict(manifest_sha256=FROZEN_MANIFEST,reader_sha256_before_after=h0,prompt_variant=variant,
                 torch=torch.__version__,transformers=transformers.__version__,python=platform.python_version(),
                 device=torch.cuda.get_device_name() if device=="cuda" else "cpu", load_reader_s=startup,
                 source_verify_parse_materialize_s=unpack_s,
                 mpnet=checkpoint_identity("mpnet"), qwen=checkpoint_identity("qwen"),
                 projector_sha256=digest(BRIDGE),ingest=ingest_cost, arms=stats,
                 source_text_utf8_bytes=sum(len(r["text"].encode()) for r in records.values()),
                 record_counts=dict(Counter(r["id"].split("/")[0] for r in records.values())),
                 source_code_sha256={f:digest(Path(f)) for f in ("pcl/oaks_reader.py","pcl/oaks_pilot.py")},
                 peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None,
                 peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved() if device=="cuda" else None)
    save(out/f"{phase}-costs.json", costs)
    score(source,out,phase)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["dev","test"])
    p.add_argument("--source",type=Path,default=Path("runs/external/oaks-b.json"))
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--work",type=Path,default=Path("runs/oaks-pilot"))
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--amended",action="store_true")
    args = p.parse_args()
    run(args.phase,args.source,args.out,args.work,args.device,args.amended)
