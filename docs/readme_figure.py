"""Draw docs/readme_figure.png from results/orallens_report/tables/T1_all_models.csv (no model is re-run)."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "text.color": "#191919", "axes.labelcolor": "#444444",
                     "xtick.color": "#444444", "ytick.color": "#191919", "svg.fonttype": "none"})
BLUE, GREY = "#257de0", "#8a8a8a"
ROOT = Path(__file__).resolve().parents[1]

rows = list(csv.DictReader((ROOT / "results/orallens_report/tables/T1_all_models.csv").open(encoding="utf-8-sig")))
x = [float(r["Proxy AUROC mean"]) for r in rows]
y = [100 * float(r["Cohort 2 whole-photo sensitivity"]) for r in rows]
fig, ax = plt.subplots(figsize=(8.6, 4.8))
for r, a, b in zip(rows, x, y):
    s = r["Model"] == "Swin-B fine-tuned"
    ax.plot(a, b, "o", ms=11 if s else 8, color=BLUE if s else GREY, mec="white", mew=1.5, zorder=3 if s else 2)
    if s:
        ax.annotate(f"Fine-tuned Swin-B: {b:.0f} of 100", (a, b), xytext=(0, 12), textcoords="offset points", ha="center", fontweight="bold")
ax.set_ylim(40, 95)
ax.set_xlabel("AUROC on public data from another source")
ax.set_ylabel("Lesions flagged at the unseen clinic (%)")
ax.set_title(f"Public-data scores did not predict clinic performance ({len(rows)} models)", loc="left", fontsize=12, fontweight="bold")
ax.grid(color="#e8e8e8")
ax.set_axisbelow(True)
ax.tick_params(length=0)
fig.tight_layout()
fig.savefig(ROOT / "docs/readme_figure.png", dpi=170, facecolor="white")
