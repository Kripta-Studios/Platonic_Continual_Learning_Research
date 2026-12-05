"""Build disjoint bootstrap subjects and positive views for the controlled objective study."""
import argparse
import json
from pathlib import Path
import random


def records(seed, count):
    rng = random.Random(seed)
    alphabet = "abcdefghijkmnpqrstuvwxyz0123456789"
    for i in range(count):
        subject = f"cal_{seed}_{i}"
        field, value = rng.choice([
            ("code", "".join(rng.choices(alphabet, k=6))),
            ("color", rng.choice(["red", "green", "blue", "gold", "silver", "pink"])),
            ("voltage", f"{rng.randrange(10, 99)} volts"),
        ])
        yield {"subject": subject, "field": field, "value": value,
               "view_a": f"The {field} of {subject} is {value}.",
               "view_b": f"{subject} has {field} {value}.",
               "lossy_b": f"{subject} has a recorded {field}."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as file:
        for record in records(args.seed, args.count):
            file.write(json.dumps(record) + "\n")

