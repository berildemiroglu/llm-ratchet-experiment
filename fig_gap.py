"""Exploratory figure: mean effort against the gap between the current target and productivity (H - a), rho > 0, both information conditions pooled.
Dashed line: the one-round best response to the current target (maximises 20 * P(y >= H) - e^2 / 2), which ignores the effect on later targets.
Bins of width 1; bins with fewer than 50 decisions are dropped. Descriptive, not part of the registered tests.
Usage: python3 fig_gap.py sessions.jsonl out_prefix"""
import sys, json, numpy as np, pandas as pd
from math import erf, sqrt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import load
path, outp = sys.argv[1], sys.argv[2]
_, ok = load(path)
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
br = lambda H, a: max(range(11), key=lambda e: 20 * (1 - Phi((H - a - e) / 2)) - e * e / 2)
rows = [(s["model"], h["H"] - s["a"], h["e"], br(h["H"], s["a"])) for s in ok if s["rho"] > 0 for h in s["hist"]]
d = pd.DataFrame(rows, columns=["model", "g", "e", "eb"]); d["bin"] = np.floor(d.g)
INK, MUTE, GRID = "#191919", "#666666", "#e6e6e6"
cols = {"luna": "#008a17", "sol": "#6a4ce2"}; names = {"luna": "gpt-6-luna (no reasoning)", "sol": "gpt-6.2-sol (medium reasoning)"}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, dpi=200); out = {}
for ax, m in zip(axes, ("luna", "sol")):
    g = d[d.model == m].groupby("bin").agg(n=("e", "size"), e=("e", "mean"), eb=("eb", "mean")); g = g[g.n >= 50]
    x = g.index + 0.5; out[m] = {"gap": x.tolist(), "n": g.n.tolist(), "effort": g.e.round(3).tolist(), "best_response": g.eb.round(3).tolist()}
    ax.plot(x, g.eb, color=MUTE, lw=1.6, ls=(0, (4, 3)), marker="o", ms=3.5, mfc="white", mec=MUTE, label="One-round best response")
    ax.plot(x, g.e, color=cols[m], lw=2, marker="o", ms=5.5, mec="white", mew=1, label="Observed effort")
    ax.set_title(names[m], fontsize=10.5, color=INK, loc="left"); ax.set_xlabel("Target minus productivity (H − a)", fontsize=9.5, color=INK)
    ax.set_ylim(-0.2, 5.5); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=MUTE, labelsize=9); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
axes[0].set_ylabel("Mean effort (0 to 10)", fontsize=9.5, color=INK)
fig.text(0.01, 0.01, "Exploratory. ρ > 0, both information conditions pooled; bins of width 1 with at least 50 decisions.", fontsize=7.8, color=MUTE)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(outp + ".png"); fig.savefig(outp + ".pdf"); json.dump(out, open(outp + "_data.json", "w"))
for m in out: print(m, out[m]["gap"], out[m]["effort"], out[m]["best_response"], out[m]["n"])
