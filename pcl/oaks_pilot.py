"""Prepare and score the frozen OAKS-B temporal reader panel without GPU imports."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import string
import time


SOURCE = "9e5c700464d0a1c7aff7b1a6a3e745a73f3e82de91b29116a7e7f9248decf31a"
TYPES = ("simple_facts", "counting_fact", "bridge_fact", "comparison_fact")
STOP = set("a an the to of is are was were where which what how many times did does do have has been who with in at and or than more had currently so far".split())
ROOT = Path("results/oaks_pilot")
PROTOCOL = Path("docs/OAKS_PILOT_PROTOCOL.md")
MOVEMENT = re.compile(r"^(\w+) (?:travelled|traveled|moved|went(?: back)?|journeyed) to (?:the )?(.+?)\.$", re.I)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    # Preserve the byte representation of the frozen Windows manifest on other OSes.
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\r\n")


def read(path):
    return json.loads(path.read_bytes())


def rank(*parts):
    return sha256("|".join(("oaks-v1-2049", *map(str, parts))).encode()).digest()


def norm(value):
    value = str(value).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", value).split())


def accepted(raw, labels):
    # OAKS-B extract_answer and exact_match_score, at c1a76e66.
    answer = re.split(r"""(?:(?:["'*#]*|###\s+)answer["'*#]*\s*:)""", raw, flags=re.I)[-1].strip()
    return bool(answer) and norm(answer) in {norm(v) for v in labels}


def terms(text):
    return set(re.findall(r"\w+", text.lower())) - STOP


def facts(world):
    bid = world["meta"]["bid"]
    return [{"id": f"{bid}/{tick}/{i}", "tick": int(tick), "index": i, "text": sentence}
            for tick, values in sorted(world["data"]["facts"].items(), key=lambda p: int(p[0]))
            for i, sentence in enumerate(values)]


def retrieve(question, cutoff, records):
    docs = [(r, terms(r["text"])) for r in records if r["tick"] <= cutoff]
    query = terms(question)
    df = Counter(term for _, bag in docs for term in query & bag)
    scored = []
    for r, bag in docs:
        score = sum(math.log((len(docs) + 1) / (df[t] + 0.5)) for t in sorted(bag & query))
        if score > 0:
            scored.append((score, r["tick"], r["index"], r["id"]))
    return [s[-1] for s in sorted(scored, reverse=True)[:3]]


def test_panel(world):
    rows = []
    for family in TYPES:
        candidates = []
        for question, item in world["data"]["qas"].items():
            if item["question_type"] != family:
                continue
            labels = {int(k): {norm(x) for x in v} for k, v in item["chunk_to_answer"].items()}
            ts = [t for t in labels if min(labels) < t - 1 and t - 1 in labels and t + 1 in labels
                  and labels[t].isdisjoint(labels[t-1]) and labels[t] == labels[t+1]]
            if ts:
                qid = item["question_id"]
                candidates.append((rank(qid), qid, question, min(ts, key=lambda t: rank(qid, t)),
                                   min(labels)))
        if not candidates:
            raise ValueError(f"No eligible {family} question in {world['meta']['bid']}")
        _, qid, question, change, first = min(candidates)
        for cohort, tick in (("first", first), ("prior", change-1), ("changed", change), ("stable", change+1)):
            rows.append(dict(qid=qid, question=question, tick=tick, family=family, cohort=cohort))
    return rows


def calibration(world, records, exclude=(), extra_salt=None):
    candidates = []
    for question, item in world["data"]["qas"].items():
        qm = re.fullmatch(r"Where is (\w+)\?", question)
        if not qm or item["question_type"] != "simple_facts":
            continue
        by_tick = {}
        for r in records:
            match = MOVEMENT.fullmatch(r["text"])
            if match and match[1] == qm[1]:
                by_tick[r["tick"]] = (r["id"], match[2])
        labels = item["chunk_to_answer"]
        eligible = [(t, rid) for t, (rid, value) in by_tick.items() if rid not in exclude and str(t) in labels
                    and accepted(value, labels[str(t)])]
        if eligible:
            qid = item["question_id"]
            tick, rid = min(eligible, key=lambda x: rank(qid, x[0]) if extra_salt is None
                            else rank(extra_salt,qid,x[0]))
            candidates.append((rank(qid), dict(qid=qid, question=question, tick=tick, family="simple_facts",
                                                cohort="readability", ids=[rid])))
    if not candidates:
        raise ValueError("No current movement statements in development stream")
    return [row for _, row in sorted(candidates)[:4]]


def load_worlds(source):
    if digest(source) != SOURCE:
        raise ValueError("Unexpected source digest")
    return {w["meta"]["bid"]: w for w in read(source)}


def prepare(source, out):
    worlds = load_worlds(source)
    dev = [f"OAKSB{i:02}" for i in range(4)]
    test = [f"OAKSB{i:02}" for i in range(4, 12)]
    assert set(worlds) == set(dev + test)
    manifest = dict(source=SOURCE, protocol=digest(PROTOCOL), dev_streams=dev,
                    test_streams=test, dev=[], test=[])
    costs = []
    for bid in dev + test:
        records = facts(worlds[bid])
        rows = calibration(worlds[bid], records) if bid in dev else test_panel(worlds[bid])
        for row in rows:
            if bid in test:
                start = time.perf_counter()
                row["ids"] = retrieve(row["question"], row["tick"], records)
                costs.append(time.perf_counter() - start)
            row["stream"] = bid
            assert all(i.split("/")[0] == bid and int(i.split("/")[1]) <= row["tick"] for i in row["ids"])
        manifest["dev" if bid in dev else "test"].extend(rows)
    assert len(manifest["dev"]) == 15 and len(manifest["test"]) == 128
    out.mkdir(parents=True, exist_ok=True)
    if (out/"manifest.json").exists() and read(out/"manifest.json") != manifest:
        raise ValueError("Refusing to replace a different frozen panel")
    save(out/"manifest.json", manifest)
    save(out/"retrieval-timings.json", {"test_seconds_in_manifest_order": costs, "total": sum(costs)})
    print(f"Frozen {len(manifest['dev'])} calibration and {len(manifest['test'])} test rows: {digest(out/'manifest.json')}")


def score(source, out, phase):
    worlds = load_worlds(source)
    manifest = read(out/"manifest.json")
    predictions = [json.loads(line) for line in (out/f"{phase}-raw.jsonl").read_text(encoding="utf-8").splitlines()]
    panel = {(r["qid"], r["tick"]):r for r in manifest[phase]}
    arms = ["text"] if phase == "dev" else ["text", "latent", "hybrid", "empty"]
    expected = {(q, t, a) for q, t in panel for a in arms}
    assert len(predictions) == len(expected) and {(r["qid"],r["tick"],r["arm"]) for r in predictions} == expected
    text_pred = {(r["qid"],r["tick"]):r["completion"] for r in predictions if r["arm"] == "text"}
    first_ticks = {r["qid"]:r["tick"] for r in manifest[phase] if r["cohort"]=="first"}
    scored = []
    for row in predictions:
        p = panel[row["qid"],row["tick"]]
        qs = worlds[p["stream"]]["data"]["qas"][p["question"]]
        assert qs["question_id"] == row["qid"] and row["ids"] == ([] if row["arm"] == "empty" else p["ids"])
        family, cohort = p["family"], p["cohort"]
        aliases = qs["chunk_to_answer"][str(p["tick"])]
        previous = qs["chunk_to_answer"].get(str(p["tick"]-1), [])
        responses = [(row["arm"], row["completion"])]
        if row["arm"] == "text" and phase == "test":
            # Fully recursive persistence with no later observation after its initial answer.
            responses.append(("persist_initial_text_prediction", text_pred[p["qid"],first_ticks[p["qid"]]]))
        if row["arm"] == "text" and cohort in ("changed", "stable"):
            responses.append(("carry_previous_text_prediction", text_pred[p["qid"], p["tick"]-1]))
            responses.append(("previous_gold_diagnostic", str(previous[0])))
        for arm, completion in responses:
            scored.append(dict(qid=p["qid"], tick=p["tick"], stream=p["stream"], family=family,
                               cohort=cohort, arm=arm, aliases=aliases, previous_aliases=previous,
                               completion=completion, correct=accepted(completion, aliases),
                               strict=completion.strip() in set(map(str, aliases)),
                               stale=cohort=="changed" and accepted(completion, previous)))
    groups = defaultdict(Counter)
    for r in scored:
        for key in ("all", r["cohort"], r["stream"], r["family"], r["stream"]+"/"+r["cohort"]):
            c = groups[r["arm"]+"/"+key]
            c.update(n=1, correct=int(r["correct"]), strict=int(r["strict"]), stale=int(r["stale"]))
    report = {"phase":phase, "manifest_sha256":digest(out/"manifest.json"),
              "raw_sha256":digest(out/f"{phase}-raw.jsonl"), "groups":dict(groups)}
    if phase == "dev":
        c = groups["text/all"]
        report["passed"] = c["correct"] / c["n"] >= .75
    else:
        rng = random.Random(19844)
        diffs = []
        for bid in manifest["test_streams"]:
            h = groups["hybrid/"+bid+"/changed"]
            t = groups["text/"+bid+"/changed"]
            diffs.append((h["correct"]-t["correct"])/t["n"])
        boot = sorted(sum(rng.choices(diffs,k=len(diffs)))/len(diffs) for _ in range(10000))
        report["primary_hybrid_minus_text_changed"] = dict(estimate=sum(diffs)/len(diffs),
                                                           interval95=[boot[249], boot[9749]],
                                                           per_stream=diffs)
    save(out/f"{phase}-scores.json", report)
    (out/f"{phase}-scored.jsonl").write_text("".join(json.dumps(r)+"\n" for r in scored),encoding="utf-8")
    print({k:v for k,v in groups.items() if k.endswith("/all")})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "dev", "test"])
    p.add_argument("--source", type=Path, default=Path("runs/external/oaks-b.json"))
    p.add_argument("--out", type=Path, default=ROOT)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.source, a.out)
    else:
        score(a.source, a.out, a.action)
