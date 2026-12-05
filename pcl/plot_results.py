"""Render the published study figure from its JSON summaries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/factual_fidelity.png"))
    args = parser.parse_args()
    e1 = json.loads((args.results / "e1/summary.json").read_text())
    e2 = json.loads((args.results / "e2/summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    families = list(e1["by_family_exploratory"])
    y = np.arange(len(families))
    colors = {"jepa": "#974831", "mpnet": "#25679b", "text": "#526254"}
    names = {"jepa": "Released JEPA", "mpnet": "MPNet", "text": "Oracle text"}
    for i, arm in enumerate(("jepa", "mpnet")):
        scores = [100 * e1["by_family_exploratory"][f][arm]["accuracy"] for f in families]
        axes[0].scatter(scores, y + (i - 0.5) * 0.22, color=colors[arm], label=names[arm], s=40)
    axes[0].set_yticks(y, [f.replace("_", " ").capitalize() for f in families])
    axes[0].axvline(50, linestyle=":", color="#aaaaaa")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Correct factual distinction (%)")
    axes[0].set_title("E1 · Paired paraphrase and foil", loc="left")
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    arms = [*e2["arms"], "text"]
    for i, arm in enumerate(arms):
        values = []
        for f in ("category", "code"):
            scores = (e2["controls"][f]["text"] if arm == "text"
                      else e2["arms"][arm]["evaluation"][f]["intact"])
            values.append(100 * scores["exact"] / scores["n"])
        positions = np.arange(2) + (i - (len(arms)-1)/2) * 0.22
        axes[1].bar(positions, values, width=0.20, color=colors[arm], label=names[arm])
        for x, value in zip(positions, values):
            if value == 0:
                axes[1].text(x, 1, "0", ha="center", color=colors[arm], fontsize=9)
    axes[1].set_xticks([0, 1], ["Color binding", "New four-digit code"])
    axes[1].set_ylabel("Exact generated answer (%)")
    axes[1].set_title("E2 · Frozen Qwen3-0.6B", loc="left")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].set_xlim(-2, 102)
    axes[1].set_ylim(0, 117)
    axes[1].set_yticks([0, 25, 50, 75, 100])
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

