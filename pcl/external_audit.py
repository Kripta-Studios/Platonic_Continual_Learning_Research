"""Offline OAKS-BABI answer-persistence diagnostic."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def audit(data):
    groups = defaultdict(Counter)
    ids = set()
    for world in data:
        meta, content = world["meta"], world["data"]
        stream = meta["bid"]
        if len(content["chunks"]) != meta["num_chunks"] or len(content["qas"]) != meta["num_qas"]:
            raise ValueError(f"{stream}: annotation counts differ from metadata")
        keys = sorted(map(int, content["chunks"]))
        if keys != list(range(len(keys))):
            raise ValueError(f"{stream}: chunk order has gaps")
        for item in content["qas"].values():
            qid = item["question_id"]
            if qid in ids:
                raise ValueError(f"Duplicate question {qid}")
            ids.add(qid)
            group = [groups["all"], groups[stream], groups["type/" + str(item["question_type"])]]
            labels = {int(k): v for k, v in item["chunk_to_answer"].items()}
            if not set(labels) <= set(keys):
                raise ValueError(f"Unknown chunk in {qid}")
            for counts in group:
                counts["questions"] += 1
                counts["annotated_chunks"] += len(labels)
            for i, current in labels.items():
                if i - 1 not in labels:
                    continue
                previous = labels[i - 1]
                for counts in group:
                    counts["adjacent_pairs"] += 1
                    counts["ordered_equal"] += int(current == previous)
                    counts["multiset_equal"] += int(Counter(current) == Counter(previous))
    streams = [groups[w["meta"]["bid"]] for w in data]
    return {"streams": len(data), "counts": dict(groups),
            "stream_macro_previous_multiset_exact":
                sum(g["multiset_equal"] / g["adjacent_pairs"] for g in streams) / len(streams)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw = args.input.read_bytes()
    result = audit(json.loads(raw))
    result["input_sha256"] = sha256(raw).hexdigest()
    result["source_revision"] = "0bbc4b3877eae5f9335f07c5e485aabf1d9136e9"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

