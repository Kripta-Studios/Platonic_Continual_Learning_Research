"""Freeze and evaluate the second development-only OAKS prompt calibration."""
import argparse
import json
from pathlib import Path
import time

from pcl.oaks_pilot import ROOT, accepted, calibration, digest, facts, load_worlds, read, save


DOC = Path("docs/OAKS_PROMPT_AMENDMENT.md")
VARIANTS = ("e2","demonstrations")


def prepare(source, out):
    manifest = read(out/"manifest.json")
    used = {rid for row in manifest["dev"] for rid in row["ids"]}
    worlds = load_worlds(source)
    held = []
    for bid in manifest["dev_streams"]:
        rows = calibration(worlds[bid],facts(worlds[bid]),exclude=used,extra_salt="validation-3814")
        for r in rows:
            r["stream"] = bid
        held.extend(rows)
    assert len(held) == 14 and not (used & {rid for r in held for rid in r["ids"]})
    obj = {"protocol":digest(DOC),"manifest_sha256":digest(out/"manifest.json"),"dev_fresh":held}
    path = out/"amendment-fixture.json"
    if path.exists() and read(path) != obj:
        raise ValueError("Frozen amendment fixture differs")
    save(path,obj)
    print(digest(path))


def evaluate(source, out, device):
    import torch
    from pcl.oaks_reader import DEMOS, E2_INSTRUCTION, FROZEN_MANIFEST, decode, elapsed
    from pcl.reader import Reader

    assert not read(out/"dev-scores.json")["passed"] and digest(out/"manifest.json") == FROZEN_MANIFEST
    fixture = read(out/"amendment-fixture.json")
    assert fixture["protocol"] == digest(DOC) and fixture["manifest_sha256"] == FROZEN_MANIFEST
    manifest = read(out/"manifest.json")
    worlds = load_worlds(source)
    records = {r["id"]:r for b in manifest["dev_streams"] for r in facts(worlds[b])}
    reader = Reader(device)
    fingerprint = reader.fingerprint()
    totals = {}
    with (out/"amendment-raw.jsonl").open("w",encoding="utf-8") as file:
        def trial(name, variant, panel):
            correct = 0
            gpu_s = 0.
            for row in panel:
                start = time.perf_counter()
                pred = decode(reader,row,"text",records,{},None,variant)
                seconds = elapsed(start,device)
                item = worlds[row["stream"]]["data"]["qas"][row["question"]]
                labels = item["chunk_to_answer"][str(row["tick"])]
                ok = accepted(pred["completion"],labels)
                obj = dict(**pred,qid=row["qid"],tick=row["tick"],ids=row["ids"],stage=name,
                           variant=variant,aliases=labels,correct=ok,read_s=seconds)
                file.write(json.dumps(obj)+"\n")
                file.flush()
                correct += ok
                gpu_s += seconds
            result = dict(correct=correct,n=len(panel),read_s=gpu_s)
            print(name,variant,result,flush=True)
            return result
        for v in VARIANTS:
            totals[v] = trial("selection",v,manifest["dev"])
        winner = max(VARIANTS,key=lambda v:totals[v]["correct"])
        fresh = trial("confirmation",winner,fixture["dev_fresh"])
    assert reader.fingerprint() == fingerprint
    passed = all(d["correct"]/d["n"] >= .75 for d in (totals[winner],fresh))
    save(out/"amendment-selection.json",dict(manifest_sha256=FROZEN_MANIFEST,selected=winner,
                                             selection=totals,confirmation=fresh,passed=passed,
                                             instruction=E2_INSTRUCTION,demonstrations=DEMOS,
                                             frozen_reader_sha256=fingerprint,
                                             fixture_sha256=digest(out/"amendment-fixture.json"),
                                             raw_sha256=digest(out/"amendment-raw.jsonl"),
                                             torch=torch.__version__))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","evaluate"))
    p.add_argument("--source",type=Path,default=Path("runs/external/oaks-b.json"))
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.source,args.out)
    else:
        evaluate(args.source,args.out,args.device)
