"""Compare a development-defined one-hop state tracker to the OAKS-B labels."""
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from .oaks_pilot import accepted, facts, norm

ROOT = Path(__file__).resolve().parents[1]
EVENTS = {
    "location": re.compile(r"(\w+) (?:travelled|moved|went back|went|journeyed) to the (.+?)\."),
    "acquisition": re.compile(r"(\w+) (?:grabbed|got|took|picked up) the (.+?)(?: there)?\."),
    "drop": re.compile(r"(\w+) (?:dropped|discarded|left|put down) the (.+?)(?: there)?\."),
}
QUESTIONS = {
    "location": re.compile(r"Where is (.+?)\?"),
    "acquisition": re.compile(r"Who last acquire (.+?)\?"),
    "drop": re.compile(r"Who last dropped (.+?)\?"),
}


def event_at(record):
    for kind, pattern in EVENTS.items():
        match = pattern.fullmatch(record["text"])
        if match:
            person, object_or_place = match.groups()
            return ((kind, person), object_or_place) if kind == "location" else ((kind, object_or_place), person)
    raise ValueError(f"Uncovered curated event {record['id']}")


def question_key(text):
    for kind, pattern in QUESTIONS.items():
        match = pattern.fullmatch(text)
        if match:
            return kind, match[1]
    raise ValueError(f"Uncovered simple question {text}")


def main():
    worlds = json.loads((ROOT / "runs/external/oaks-b.json").read_text(encoding="utf-8"))
    out = ROOT / "results/oaks_pilot"
    counts = {}
    with gzip.open(out / "simple-state.jsonl.gz", "wt", encoding="utf-8") as file:
        for world in worlds[4:]:
            stream = world["meta"]["bid"]
            qs = [(question_key(q), item) for q, item in world["data"]["qas"].items()
                  if item["question_type"] == "simple_facts"]
            events = facts(world)
            state = {}
            idx = 0
            for tick in sorted(map(int, world["data"]["chunks"])):
                while idx < len(events) and events[idx]["tick"] <= tick:
                    key, value = event_at(events[idx])
                    state[key] = value, events[idx]["id"]
                    idx += 1
                for key, q in qs:
                    answers = q["chunk_to_answer"]
                    if str(tick) not in answers:
                        continue
                    gold = answers[str(tick)]
                    old = answers.get(str(tick - 1), [])
                    changed = bool(old) and {norm(v) for v in old}.isdisjoint({norm(v) for v in gold})
                    value, eid = state.get(key, ("Unknown", None))
                    correct = accepted(value, gold)
                    stale = changed and accepted(value, old)
                    group = "changed" if changed else "first" if not old else "non-disjoint"
                    for label in ("all", group, stream + "/" + group):
                        counts.setdefault(label, Counter()).update(n=1, correct=correct, stale=stale)
                    record = dict(qid=q["question_id"], tick=tick, group=group, witness=eid,
                                  prediction=value, gold=gold, correct=correct, stale=stale)
                    file.write(json.dumps(record) + "\n")
    (out / "simple-state-report.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print({k:v for k,v in counts.items() if "/" not in k})


if __name__ == "__main__":
    main()
