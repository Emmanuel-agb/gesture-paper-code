"""Figure 1 for the gesture paper, generated from results/day3_numbers.json only.
Panel (a): normalized accuracy and unknown rejection at K=5 for all methods.
Panel (b): normalized accuracy vs K for six representative methods.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

with open("/home/hatch/workspace/your_files/gesture-paper/results/day3_numbers.json") as f:
    d = json.load(f)

t = d["test_results"]

labels = {
    "euclid_C0": "Euclid C0",
    "euclid_C1": "Euclid C1",
    "maha_C0": "Maha C0",
    "maha_C1": "Maha C1",
    "maha_weib_C0": "Maha+Weib C0",
    "maha_weib_C1": "Maha+Weib C1",
    "gauss_C0": "Gauss C0",
    "gauss_C1": "Gauss C1",
    "msp_B1": "MSP (B1)",
    "openmax_B2": "OpenMax (B2)",
}
order = list(labels.keys())

fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4))

# Panel (a): NA and AUS at K=5
ax = axes[0]
na = [t["5"][m]["NA"] for m in order]
aus = [t["5"][m]["AUS"] for m in order]
x = np.arange(len(order))
w = 0.38
ax.bar(x - w / 2, na, w, label="Normalized accuracy", color="#4477aa")
ax.bar(x + w / 2, aus, w, label="Unknown rejection", color="#cc6677")
ax.set_xticks(x)
ax.set_xticklabels([labels[m] for m in order], rotation=45, ha="right", fontsize=7.5)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score", fontsize=9)
ax.set_title("(a) K = 5, test pool", fontsize=9)
ax.legend(fontsize=7.5, loc="lower left")
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)

# Panel (b): NA vs K
ax = axes[1]
sel = ["gauss_C1", "maha_weib_C1", "maha_weib_C0", "maha_C0", "msp_B1", "openmax_B2"]
ks = [1, 5, 10]
for m in sel:
    vals = [t[str(k)][m]["NA"] for k in ks]
    ax.plot(ks, vals, marker="o", linewidth=1.5, label=labels[m])
ax.set_xticks(ks)
ax.set_xlabel("Support size K (shots per class)", fontsize=9)
ax.set_ylabel("Normalized accuracy", fontsize=9)
ax.set_title("(b) Normalized accuracy vs support size", fontsize=9)
ax.set_ylim(0.80, 0.96)
ax.legend(fontsize=7.5, loc="lower right")
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig("/home/hatch/workspace/your_files/gesture-paper/figure_1.png", dpi=300)
fig.savefig("/home/hatch/workspace/your_files/gesture-paper/figure_1.pdf")
print("saved figure_1.png and figure_1.pdf")
# sanity: print the plotted values
for m in order:
    print(labels[m], "K5 NA=%.4f AUS=%.4f" % (t["5"][m]["NA"], t["5"][m]["AUS"]))
for m in sel:
    print(labels[m], "NA K1/5/10:", ["%.4f" % t[str(k)][m]["NA"] for k in ks])
