"""Verify trace identity and score parity against the pinned upstream OAKS functions."""
import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from pcl.oaks_pilot import ROOT, digest, facts, load_worlds, read, save


UPSTREAM = "b3eac540056df231babf22a048841ebbd82081fa7e89b9aa1cd6f73a5ce3893b"


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def audit(source, scorer, out):
    if digest(scorer) != UPSTREAM:
        raise ValueError("Upstream evaluation source differs from pinned code")
    funcs = {"extract_answer","_normalize_answer","exact_match_score"}
    tree = ast.parse(scorer.read_bytes())
    code = ast.Module(body=[node for node in tree.body if isinstance(node,ast.FunctionDef)
                            and node.name in funcs],type_ignores=[])
    namespace = {"re":re}
    exec(compile(code,"verified_oaks_upstream_functions","exec"),namespace)
    parity = Counter()
    for fname in ("dev-scored.jsonl","amendment-raw.jsonl","test-scored.jsonl"):
        for r in lines(out/fname):
            ans = namespace["extract_answer"](r["completion"])
            official = bool(ans) and namespace["exact_match_score"](ans,r["aliases"])
            assert official == r["correct"], (fname,r["qid"],r["tick"])
            parity[fname] += 1
    panel = {(r["qid"],r["tick"]):r for r in read(out/"manifest.json")["test"]}
    worlds = load_worlds(source)
    docs = {r["id"]:r for w in worlds.values() for r in facts(w)}
    by_input = defaultdict(list)
    for r in lines(out/"test-raw.jsonl"):
        p = panel[r["qid"],r["tick"]]
        assert r["ids"] == ([] if r["arm"]=="empty" else p["ids"])
        expected = set(r["ids"]) if r["arm"]=="latent" else set(r["ids"][1:]) if r["arm"]=="hybrid" else set()
        assert set(r["latent_ids"]) == expected
        ids = sorted(r["ids"],key=lambda k:(docs[k]["tick"],docs[k]["index"]))
        assert all(k.startswith(p["stream"]+"/") and docs[k]["tick"]<=r["tick"] for k in ids)
        # A given latent ID refers to the same reopened bfloat16 vector. Text inputs
        # expose tick, index and sentence, which can coincide across different streams.
        signature = tuple((docs[k]["tick"], docs[k]["index"], "latent", k) if k in expected
                          else (docs[k]["tick"],docs[k]["index"],"text",docs[k]["text"]) for k in ids)
        by_input[p["question"],signature].append((r["arm"],r["qid"],r["tick"],tuple(r["generated_ids"])))
    repeats = [v for v in by_input.values() if len(v)>1]
    mismatches = [v for v in repeats if len({r[-1] for r in v})!=1]
    report = dict(scorer_sha256=UPSTREAM,upstream_parity_counts=parity,heldout_rows=sum(map(len,by_input.values())),
                  distinct_reconstructed_inputs=len(by_input),repeated_input_groups=len(repeats),
                  predictions_in_repeated_groups=sum(map(len,repeats)),groups_with_token_differences=len(mismatches),
                  differing_groups=mismatches)
    save(out/"trace-audit.json",report)
    print({k:v for k,v in report.items() if k!="differing_groups"})
    assert not mismatches, "Identical reconstructed inputs gave different generated token sequences"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("runs/external/oaks-b.json"))
    p.add_argument("--scorer",type=Path,default=Path("runs/external/oaks-evaluate.py"))
    p.add_argument("--out",type=Path,default=ROOT)
    args = p.parse_args()
    audit(args.source,args.scorer,args.out)
