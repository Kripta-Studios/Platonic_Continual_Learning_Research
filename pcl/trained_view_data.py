"""Deterministic four-digit bootstrap and disjoint paired view-search panels."""
import argparse
import json
from pathlib import Path
import random

CANDIDATES = ("natural", "lossy", "slots", "positions")
COLORS = ("blue", "green", "red", "orange", "purple", "yellow", "black", "white")


def canonical(subject, field, value):
    return f"The {field} of unit {subject} is {value}."


def write_data(destination):
    destination.mkdir(parents=True, exist_ok=False)
    history = [json.loads(x) for x in Path("results/e2/facts.jsonl").read_text().splitlines()]
    train_codes = sorted({r["answer"] for r in history if r["family"] == "code" and r["split"] == "bootstrap"})
    assert len(train_codes) == 256
    rng = random.Random(17021)
    boot = []
    for i in range(20000):
        subject = f"BOOT{rng.getrandbits(52):013x}"
        field = "access code" if i % 2 else "color"
        value = rng.choice(train_codes if i % 2 else COLORS)
        slot = f"unit = {subject} ; field = {field} ; value = {value}."
        positions = " ".join(f"digit {j+1} is {d}." for j, d in enumerate(value))
        boot.append({"subject": subject, "field": field, "value": value,
                     "view_a": canonical(subject, field, value),
                     "natural": f"Unit {subject} has {field} {value}.",
                     "lossy": f"Unit {subject} has a recorded {field}.", "slots": slot,
                     "positions": f"Unit {subject}, access code. {positions}" if i % 2 else slot})
    assert len({r["subject"] for r in boot}) == len(boot)
    for name in CANDIDATES:
        with (destination / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n") as log:
            for r in boot:
                log.write(json.dumps({k: r[k] for k in ("subject", "field", "value", "view_a")}
                                     | {"view_b": r[name]}) + "\n")

    seen = {r["answer"] for r in history if r["family"] == "code"}
    assert not seen.intersection(["0739", "0793"])
    seen.update(["0739", "0793"])
    def codepair(leading):
        while True:
            num = rng.randrange(1000) if leading else rng.randrange(1000, 10000)
            v = f"{num:04d}"
            i, j = rng.sample(range(1, 4), 2)
            digits = list(v)
            digits[i], digits[j] = digits[j], digits[i]
            w = "".join(digits)
            if v != w and v not in seen and w not in seen:
                seen.update([v, w])
                return v, w
    rows = []
    def add(split, world, count, pair):
        for i in range(count):
            for field in ("color", "access code"):
                subject = f"unit{rng.getrandbits(52):013x}"
                if field == "color":
                    values = rng.sample(COLORS, 2)
                elif (split, world, i) == ("test", 0, 0):
                    values = ["0739", "0793"]
                else:
                    values = codepair(i % 4 == 0)
                for version, value in enumerate(values if pair else values[:1]):
                    rows.append({"id": f"{subject}-{version}", "subject": subject,
                                 "world": world, "split": split, "field": field, "version": version,
                                 "question": f"Which {field} is recorded for unit {subject}?",
                                 "answer": value, "statement": canonical(subject, field, value)})
    add("anchor", -1, 150, False)
    add("validation", -1, 75, True)
    for world in range(5):
        add("test", world, 24, True)
    assert len({r["id"] for r in rows}) == len(rows) == 1080
    with (destination / "panels.jsonl").open("x", encoding="utf-8", newline="\n") as output:
        for record in rows:
            output.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    write_data(p.parse_args().destination)

