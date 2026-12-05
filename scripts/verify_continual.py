"""Re-score the public continual study archives without model weights."""
from collections import Counter
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def read_rows(study, filename):
    with gzip.open(ROOT / study / filename, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def main():
    questions = {r["id"]: r for r in read_rows("frozen_stream", "questions.jsonl.gz")}
    ranks = {r["id"]: r for r in read_rows("frozen_stream", "ranked.jsonl.gz")}
    events = read_rows("frozen_stream", "events.jsonl.gz")
    history = {}
    for event in events:
        history.setdefault((event["subject"], event["relation"]), []).append(event)
    for query_id, q in questions.items():
        versions = [e for e in history.get((q["subject"], q["field"]), [])
                    if e["observed_at"] <= q["cutoff"] and e["valid_from"] <= q["at"]]
        latest = versions[-1] if versions and versions[-1]["operation"] != "retract" else None
        assert q["answer"] == (latest["value"] if latest else "unknown")
        assert ranks[query_id]["accepted_id"] == (latest["event_id"] if latest else None)
    for study in ("frozen_stream", "trained_replay", "slot_stream"):
        report = json.loads((ROOT / study / "report.json").read_text())
        scores = Counter()
        totals = Counter()
        seen = set()
        for r in read_rows(study, "predictions.jsonl.gz"):
            query_id = r.get("question_id", r.get("id"))
            q = questions[query_id]
            assert r["answer"] == q["answer"]
            hit = q["answer"] == r["completion"].strip()
            assert hit == r["correct"]
            arm = r.get("condition", "all")
            assert (arm, query_id) not in seen
            seen.add((arm, query_id))
            scores[arm] += hit
            totals[arm] += 1
        for arm, n in totals.items():
            cell = report["counts"][arm if study == "slot_stream" else "all/" + arm]
            assert n == cell["n"] and scores[arm] == cell.get("correct", cell.get("exact"))
            assert n == (320 if study == "slot_stream" else 640)
            print(f"{study:16} {arm:18} {scores[arm]}/{n}")


if __name__ == "__main__":
    main()
