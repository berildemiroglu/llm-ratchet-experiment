"""Figure: mean effort by rho for each model, against the myopic and forward-looking benchmarks.
Means over productivity levels and wordings; bands are 95% session-level bootstrap intervals.
At rho = 0 the target never moves, so both benchmarks equal the static optimum (0, 0, 4, 4, 3 for a = -2..2).
Usage: python3 fig_effort.py sessions.jsonl out_prefix [nboot]"""
import sys, json, collections, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import load, sess_mean, cell_key, bench
path, outp = sys.argv[1], sys.argv[2]; nboot = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
_, ok = load(path)
cells = collections.defaultdict(list)
for s in ok: cells[cell_key(s)].append(sess_mean(s))
A, W, R = [-2, -1, 0, 1, 2], ["A", "B"], [0.0, 0.25, 0.5, 0.75, 1.0]
STATIC = {-2: 0, -1: 0, 0: 4, 1: 4, 2: 3}
def curve(c, model, info): return np.array([np.mean([np.mean(c[(model, r, info, a, w)]) for a in A for w in W]) for r in R])
my = np.array([np.mean([STATIC[a] if r == 0 else bench[f"a{a}_rho{r}"]["myopic"] for a in A]) for r in R])
fw = np.array([np.mean([STATIC[a] if r == 0 else bench[f"a{a}_rho{r}"]["forward"] for a in A]) for r in R])
rng = np.random.default_rng(13); res = {}
for model in ("luna", "sol"):
    for info in ("disclosed", "undisclosed"):
        pt = curve(cells, model, info); bs = []
        for _ in range(nboot):
            c = {k: [v[i] for i in rng.integers(0, len(v), len(v))] for k, v in cells.items()}
            bs.append(curve(c, model, info))
        res[(model, info)] = (pt, *np.percentile(bs, [2.5, 97.5], axis=0))
json.dump({"rho": R, "myopic": my.tolist(), "forward": fw.tolist(), **{f"{m}_{i}": [x.tolist() for x in v] for (m, i), v in res.items()}}, open(outp + "_data.json", "w"))
GREEN, VIOLET, INK, MUTE, GRID = "#008a17", "#6a4ce2", "#191919", "#666666", "#e6e6e6"
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, dpi=200)
for ax, info, ttl in zip(axes, ("disclosed", "undisclosed"), ("Rule disclosed", "Rule not disclosed")):
    ax.plot(R, my, color=MUTE, lw=1.4, ls=(0, (4, 3))); ax.plot(R, fw, color=MUTE, lw=1.4, ls=(0, (1, 2)))
    for model, col, mk, lab in (("luna", GREEN, "o", "gpt-6-luna"), ("sol", VIOLET, "s", "gpt-6.2-sol")):
        pt, lo, hi = res[(model, info)]
        ax.fill_between(R, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(R, pt, color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.2, label=lab)
    ax.set_title(ttl, fontsize=10.5, color=INK, loc="left")
    ax.set_xticks(R); ax.set_xlabel("Target adjustment speed ρ", fontsize=9.5, color=INK)
    ax.set_ylim(-0.2, 4.2); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=MUTE, labelsize=9)
axes[0].set_ylabel("Mean effort (0 to 10)", fontsize=9.5, color=INK)
for ax in axes:
    ax.text(0.99, 2.85, "myopic benchmark", fontsize=8, color=MUTE, ha="right")
    ax.text(0.99, 0.12, "forward-looking benchmark", fontsize=8, color=MUTE, ha="right")
axes[0].legend(frameon=False, fontsize=9, loc="upper right")
fig.text(0.01, 0.01, "Means over productivity levels and wordings. Bands: 95% session-level bootstrap intervals (B = 1,000). At ρ = 0 the two benchmarks coincide.", fontsize=7.6, color=MUTE)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(outp + ".png"); fig.savefig(outp + ".pdf")
for k, v in res.items(): print(k, np.round(v[0], 2))
print("myopic", np.round(my, 2), "forward", np.round(fw, 2))
