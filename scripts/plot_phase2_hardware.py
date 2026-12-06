"""Plot all 45 hardware cells directly from the measured oracle timings."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


def main():
    folder = Path(__file__).resolve().parents[1] / "results/phase2"
    report = json.loads((folder / "hardware.json").read_bytes())
    cells = {(c["length"], c["batch"], c["output"]): c for c in report["cells"]}
    lengths, batches = (512, 1024, 2048, 4096, 8192), (1, 4, 8)
    colors = ListedColormap(["#e7e7e7", "#f2dece", "#a3d8c8"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    for ax, output in zip(axes, (4, 16, 64)):
        category = np.zeros((3, 5))
        for i, b in enumerate(batches):
            for j, length in enumerate(lengths):
                cell = cells[length, b, output]
                category[i, j] = (2 if cell["passes"] else 1) if "samples" in cell else 0
                label = f"{cell['p95_ratio']:.2f}" if "samples" in cell else "OOM"
                ax.text(j, i, label, ha="center", va="center", fontsize=9)
        ax.imshow(category, cmap=colors, vmin=0, vmax=2, aspect="auto")
        ax.set_xticks(range(5), [str(n) for n in lengths], rotation=35)
        ax.set_yticks(range(3), batches)
        ax.set_xlabel("Tokens de evidencia")
        ax.set_title(f"Salida de {output} tokens")
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Tamaño del lote")
    fig.suptitle(
        "Latencia p95 del oráculo de 16 tokens / texto completo\nVerde ≤ 0,55 · Gris = memoria insuficiente",
        fontsize=13,
    )
    fig.savefig(folder / "hardware-frontier.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
