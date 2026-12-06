"""Sampling requirements shared by Phase 2 confirmatory experiments."""

from collections import defaultdict

SEEDS = (7, 17, 29)


def validate_panel(rows, minimum=256):
    """Require the same independent item IDs on every seed within each stratum."""
    panels = defaultdict(lambda: defaultdict(set))
    for row in rows:
        items = panels[row["stratum"]][row["seed"]]
        if row["item"] in items:
            raise ValueError("Duplicate item within a seed and stratum")
        items.add(row["item"])
    if not panels:
        raise ValueError("Empty panel")
    for seeds in panels.values():
        items = next(iter(seeds.values()))
        if len(seeds) < 3 or len(items) < minimum or any(ids != items for ids in seeds.values()):
            raise ValueError("Insufficient or unpaired confirmatory panel")
