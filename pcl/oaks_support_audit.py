"""Reconcile blind simple-event witnesses and identical inputs on changing questions."""
import json
import argparse
from collections import Counter
from pathlib import Path

from .oaks_pilot import accepted

ROOT = Path(__file__).resolve().parents[1]
WITNESSES = {
    "OAKSB04_q006": ("OAKSB04/28/1", "Marinth"),
    "OAKSB05_q004": ("OAKSB05/51/2", "Serava"),
    "OAKSB06_q007": ("OAKSB06/52/1", "Danvion"),
    "OAKSB07_q007": ("OAKSB07/16/1", "Serava"),
    "OAKSB08_q001": ("OAKSB08/52/1", "Latticewood Garden"),
    "OAKSB09_q005": ("OAKSB09/17/1", "Marinth"),
    "OAKSB10_q008": ("OAKSB10/13/1", "Serava"),
    "OAKSB11_q002": ("OAKSB11/14/3", "Moondrop Bathroom"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-transitions", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "results/oaks_pilot"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    worlds = {w["meta"]["bid"]: w["data"] for w in json.loads(
        (ROOT / "runs/external/oaks-b.json").read_text(encoding="utf-8"))}
    pairs = {}
    for r in manifest["test"]:
        pairs.setdefault(r["qid"], {})[r["cohort"]] = r
    inputs, audit = [], []
    for qid, panels in pairs.items():
        prior, changed = panels["prior"], panels["changed"]
        world = worlds[changed["stream"]]
        labels = world["qas"][changed["question"]]["chunk_to_answer"]
        gold, old = labels[str(changed["tick"])], labels[str(prior["tick"])]
        assert not any(accepted(str(v), gold) for v in old)
        same = set(prior["ids"]) == set(changed["ids"])
        hybrid_same = same and prior["ids"][:1] == changed["ids"][:1]
        inputs.append(dict(qid=qid, family=changed["family"], identical_text_and_latent=same,
                           identical_hybrid=hybrid_same))
        if qid in WITNESSES:
            eid, answer = WITNESSES[qid]
            _, when, index = eid.split("/")
            fact = world["facts"][when][int(index)]
            witness_in_raw = fact.lower() in " ".join(world["chunks"][when].lower().split())
            audit.append(dict(qid=qid, witness=eid, implied=answer, gold=gold, previous_gold=old,
                              in_retrieval=eid in changed["ids"], in_raw_chunk=witness_in_raw,
                              matches_gold=accepted(answer, gold), witness_tick=int(when),
                              label_change_tick=changed["tick"]))
    assert len(inputs) == 32 and len(audit) == 8
    report = dict(pairs=inputs, blind_witnesses=audit,
                  identical_text_and_latent=sum(r["identical_text_and_latent"] for r in inputs),
                  identical_hybrid=sum(r["identical_hybrid"] for r in inputs),
                  matches_released_label=sum(r["matches_gold"] for r in audit))
    (folder / "support-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({k:v for k,v in report.items() if isinstance(v,int)})
    if args.score_transitions:
        rows = [json.loads(line) for line in (folder / "test-scored.jsonl").read_text(
            encoding="utf-8").splitlines()]
        by_key = {(r["qid"], r["arm"], r["cohort"]):r["correct"] for r in rows}
        counts = {}
        for r in inputs:
            for arm in ("text","latent","hybrid","empty"):
                unchanged_input = (arm == "empty" or r[
                    "identical_hybrid" if arm == "hybrid" else "identical_text_and_latent"])
                before, after, stable = [by_key[r["qid"], arm, state]
                                         for state in ("prior","changed","stable")]
                for label in (arm, arm + ("/same-input" if unchanged_input else "/different-input")):
                    counts.setdefault(label, Counter()).update(n=1, correct_before_and_after=before and after,
                                                               correct_all_three=before and after and stable)
        (folder / "transition-audit.json").write_text(json.dumps(counts, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
