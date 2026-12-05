"""Plot exact code readout as a function of the number of hypotheses scored."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/iterative_inversion"


def fraction(cell):
    return cell["correct"] / cell["n"]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4), sharey=True)
    colors = {"mpnet": "#0d6b73", "jepa": "#a44724"}
    for encoder in ("mpnet", "jepa"):
        known = json.loads((DATA / f"posthoc-canonical-{encoder}-report.json").read_text())["paired"]
        novel = json.loads((DATA / f"heldout-{encoder}-report.json").read_text())["summary"]
        for method, style in (("edits", "--"), ("learned-correction", "-")):
            budgets = [16, 32, 64]
            canonical = [known[f"{method}/{budget}"] for budget in budgets]
            ys = [r["canonical_exact"] / r["subjects"] for r in canonical]
            zs = [fraction(novel[f"all/{method}/{budget}/any"]) for budget in budgets]
            for ax, values in zip(axes, (ys, zs)):
                ax.plot(range(3), values, color=colors[encoder], linestyle=style,
                        marker="o" if encoder == "mpnet" else "s", label=f"{encoder.upper()} · {method}")
    for ax, title in zip(axes, ("Known template (post hoc)\n64 reads, same 64 subjects",
                                "Three unseen writing templates\n192 reads, 64 subjects")):
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xticks(range(3), ["16", "32", "64"])
        ax.set_xlabel("Hypotheses scored per read")
        ax.set_ylim(-0.02, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Exact four-digit answer")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .14, 1, 1))
    fig.savefig(DATA / "reader-budget.png", dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    main()
