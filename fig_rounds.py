"""Figure: mean effort by round, for each rho (rule disclosed), per model. Means over productivity levels and wordings.
Usage: python3 fig_rounds.py sessions.jsonl out_prefix [info]"""
import sys, json, collections, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import load
path, outp = sys.argv[1], sys.argv[2]; info = sys.argv[3] if len(sys.argv) > 3 else "disclosed"
_, ok = load(path)
by = collections.defaultdict(list)
for s in ok:
    if s["info"] == info: by[(s["model"], s["rho"])].append([h["e"] for h in s["hist"]])
R = [0.0, 0.25, 0.5, 0.75, 1.0]
INK, MUTE, GRID = "#191919", "#666666", "#e6e6e6"
cols = {0.0: "#9c9c9c", 0.25: "#a9c8f0", 0.5: "#6fa5e8", 0.75: "#257de0", 1.0: "#0f3f80"}
names = {"luna": "gpt-6-luna (no reasoning)", "sol": "gpt-6.2-sol (medium reasoning)"}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, dpi=200)
out = {}
for ax, model in zip(axes, ("luna", "sol")):
    for r in R:
        m = np.mean(by[(model, r)], axis=0); out[f"{model}_{r}"] = m.tolist()
        ax.plot(range(1, 21), m, color=cols[r], lw=2 if r else 1.6, ls="-" if r else (0, (4, 3)), marker="o", ms=3.2, mec="white", mew=0.6, label=f"ρ = {r:g}")
    ax.set_title(names[model], fontsize=10.5, color=INK, loc="left")
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("Round", fontsize=9.5, color=INK); ax.set_xlim(0.5, 20.5)
    ax.set_ylim(-0.1, 5); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=MUTE, labelsize=9)
axes[0].legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3, handlelength=1.6, columnspacing=1.0)
axes[0].set_ylabel("Mean effort (0 to 10)", fontsize=9.5, color=INK)
lab = "Rule disclosed" if info == "disclosed" else "Rule not disclosed"
fig.text(0.01, 0.01, f"{lab}. Means over productivity levels, wordings and sessions (80 sessions per line).", fontsize=7.8, color=MUTE)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(outp + ".png"); fig.savefig(outp + ".pdf")
json.dump(out, open(outp + "_data.json", "w"))
for k, v in out.items(): print(k, np.round(v[[0, 4, 9, 14, 18, 19]] if isinstance(v, np.ndarray) else [v[i] for i in (0, 4, 9, 14, 18, 19)], 2))
