"""Plots run-6-arm-23-metrics.csv to run-6-arm-23-metrics.png.

Run: uv run --with matplotlib python docs/arch/plot_metrics.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
SERIES, SECOND, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
PANELS = [  # column, title, lower is better
    ("mel", "Mel loss", True),
    ("stft", "STFT loss", True),
    ("cpp", "CPP (twang)", True),
    ("shimmer", "Shimmer", True),
    ("band_4_8khz", "Periodicity 4–8 kHz", False),
    ("hf_pulse", "HF pulse", False),
    ("rpd", "RPD", False),
]

rows = list(csv.DictReader(open(HERE / "run-6-arm-23-metrics.csv")))
runs = [r for r in rows if r["step"] != "kokoro"]
kokoro = next(r for r in rows if r["step"] == "kokoro")
steps = [int(r["step"]) / 1000 for r in runs]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), constrained_layout=True)
for ax, (column, title, lower) in zip(axes.flat, PANELS):
    ax.plot(steps, [float(r[column]) for r in runs], color=SERIES, lw=2, marker="o", ms=4)
    if column == "cpp":
        ax.plot(steps, [float(r["cpp_probe5"]) for r in runs], color=SECOND, lw=2, marker="o", ms=4)
        ax.annotate("all probes", (steps[-1], float(runs[-1]["cpp"])), xytext=(4, 6),
                    textcoords="offset points", color=INK, fontsize=8)
        ax.annotate("probe 5", (steps[-1], float(runs[-1]["cpp_probe5"])), xytext=(4, -10),
                    textcoords="offset points", color=INK, fontsize=8)
    if kokoro[column]:
        ax.axhline(float(kokoro[column]), color=MUTED, lw=1, ls="--")
        ax.annotate("Kokoro", (0, float(kokoro[column])), xycoords=("axes fraction", "data"),
                    xytext=(3, 3), textcoords="offset points", color=MUTED, fontsize=8)
    ax.axvline(8, color=GRID, lw=1)
    ax.set_title(f"{title} ({'lower' if lower else 'higher'} is better)" if not kokoro[column]
                 else f"{title} (Kokoro is the target)", fontsize=9, loc="left")
    ax.set_xlabel("step (k)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes.flat[-1].axis("off")
axes.flat[-1].text(0, 0.5, "Run 6 (arm 23), the convnext-src head.\nThe GAN starts at 8k (light line).\n"
                   "Dashed: Kokoro, the teacher.\nv0.2.0 is step 50k.", color=MUTED, va="center")
fig.savefig(HERE / "run-6-arm-23-metrics.png", dpi=120)
