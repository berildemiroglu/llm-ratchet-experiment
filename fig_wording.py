"""Figure: foresight index by wording (A, B) and information condition, averaged over rho > 0 and productivity levels.
Bars: 95% session-level bootstrap intervals. Usage: python3 fig_wording.py sessions.jsonl out_prefix [nboot]"""
import sys, json, collections, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import load, sess_mean, cell_key, bench, RH
path, outp = sys.argv[1], sys.argv[2]; nboot = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
_, ok = load(path)
cells = collections.defaultdict(list)
for s in ok: cells[cell_key(s)].append(sess_mean(s))
A = [-2, -1, 0, 1, 2]
def fi(c, model, info, w):
    v = []
    for r in RH:
        for a in A:
            b = bench[f"a{a}_rho{r}"]
            v.append((np.mean(c[(model, r, info, a, w)]) - b["myopic"]) / (b["forward"] - b["myopic"]))
    return float(np.mean(v))
rng = np.random.default_rng(17); res = {}
for model in ("luna", "sol"):
    for info in ("disclosed", "undisclosed"):
        for w in ("A", "B"):
            pt = fi(cells, model, info, w); bs = []
            for _ in range(nboot):
                c = {k: [v[i] for i in rng.integers(0, len(v), len(v))] for k, v in cells.items() if k[0] == model and k[2] == info and k[4] == w}
                bs.append(fi(c, model, info, w))
            res[(model, info, w)] = (pt, *np.percentile(bs, [2.5, 97.5]))
json.dump({f"{m}_{i}_{w}": list(v) for (m, i, w), v in res.items()}, open(outp + "_data.json", "w"))
BLUE, ORANGE, INK, MUTE, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, dpi=200)
names = {"luna": "gpt-6-luna (no reasoning)", "sol": "gpt-6.2-sol (medium reasoning)"}
pos = {("disclosed", "A"): 0, ("disclosed", "B"): 1, ("undisclosed", "A"): 2.6, ("undisclosed", "B"): 3.6}
for ax, model in zip(axes, ("luna", "sol")):
    ax.axhline(0, color=MUTE, lw=1, ls=(0, (4, 3))); ax.axhline(1, color=MUTE, lw=1, ls=(0, (4, 3)))
    for (info, w), x in pos.items():
        pt, lo, hi = res[(model, info, w)]; col = BLUE if info == "disclosed" else ORANGE
        ax.plot([x, x], [lo, hi], color=col, lw=2, solid_capstyle="round")
        ax.plot(x, pt, marker="o", ms=9, color=col, mfc=col if w == "A" else "white", mec=col, mew=2, zorder=3)
        if pt > 0.95: ax.text(x, pt - 0.07, f"{pt:.2f}", fontsize=8.5, color=INK, va="top", ha="center")
        else: ax.text(x + 0.16, pt, f"{pt:.2f}", fontsize=8.5, color=INK, va="center")
    ax.set_xticks([0.5, 3.1]); ax.set_xticklabels(["Rule disclosed", "Rule not disclosed"], fontsize=9.5, color=INK)
    ax.set_xlim(-0.6, 4.6); ax.set_ylim(-0.15, 1.15)
    ax.set_title(names[model], fontsize=10.5, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(axis="y", colors=MUTE, labelsize=9); ax.tick_params(axis="x", colors=MUTE, length=0)
    ax.text(-0.5, 1.03, "forward-looking benchmark", fontsize=8, color=MUTE, va="bottom")
    ax.text(-0.5, 0.03, "myopic benchmark", fontsize=8, color=MUTE, va="bottom")
axes[0].set_ylabel("Foresight index", fontsize=9.5, color=INK)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", ms=8, color=MUTE, label="Wording A"), Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=MUTE, mew=2, color=MUTE, label="Wording B")]
axes[1].legend(handles=h, frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0.0, 0.42))
fig.text(0.01, 0.01, "Means over ρ in {0.25, 0.5, 0.75, 1} and productivity levels. Bars: 95% session-level bootstrap intervals (B = 1,000).", fontsize=7.8, color=MUTE)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(outp + ".png"); fig.savefig(outp + ".pdf")
for k, v in res.items(): print(k, [round(x, 2) for x in v])
