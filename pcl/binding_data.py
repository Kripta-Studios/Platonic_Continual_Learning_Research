"""Paired adversarial swaps under disjoint train and test syntax for Q-CAM G0."""

import random

from .reader import COLORS
from .stream_v2 import NAMES


def examples(split, count, seed, regime=None):
    rng = random.Random(seed)
    if split not in ("train", "test"):
        raise ValueError(split)
    names = NAMES[:128] if split == "train" else NAMES[128:]
    rows = []
    for i in range(count):
        a, b = rng.sample(names, 2)
        c, d = rng.sample(COLORS, 2)
        target = rng.choice((a, b))
        order = rng.randrange(2)
        for swapped, (x, y) in enumerate(((c, d), (d, c))):
            if split == "train" or regime == "A":
                facts = [f"The color of {a} is {x}.", f"The color of {b} is {y}."]
                if regime == "B" and i % 3 == 1:
                    facts = [f"{a} was assigned {x}.", f"{b} was assigned {y}."]
                elif regime == "B" and i % 3 == 2:
                    facts = [f"{a}'s color is {x}.", f"{b}'s color is {y}."]
                question = f"What color is assigned to {target}?"
            elif i % 2:
                facts = [f"{x.title()} designates {a}.", f"{y.title()} designates {b}."]
                question = f"Which shade designates {target}?"
            else:
                facts = [
                    f"For {a}, the assigned hue reads {x}.",
                    f"For {b}, the assigned hue reads {y}.",
                ]
                question = f"Give the hue recorded beside {target}."
            if order:
                facts.reverse()
            rows.append(
                {
                    "item": i,
                    "subject": target,
                    "pair_id": i,
                    "swapped": swapped,
                    "statement": " ".join(facts),
                    "question": question,
                    "answer": x if target == a else y,
                }
            )
    return rows
