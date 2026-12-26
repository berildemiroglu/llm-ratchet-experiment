"""Figure: foresight index (FI) by rho, model and information condition, with session-level bootstrap intervals.
FI = (mean effort - myopic benchmark) / (forward-looking benchmark - myopic benchmark), averaged over productivity levels and wordings.
Usage: python3 fig_fi.py sessions.jsonl out_prefix [nboot]"""
import sys, json, collections, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import load, sess_mean, cell_key, bench, RH
path, outp = sys.argv[1], sys.argv[2]; nboot = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
_, ok = load(path)
cells = collections.defaultdict(list)
for s in ok: cells[cell_key(s)].append(sess_mean(s))
A, W = [-2, -1, 0, 1, 2], ["A", "B"]
def fi_curve(c, model, info):
    out = []
    for r in RH:
        v = []
        for a in A:
            b = bench[f"a{a}_rho{r}"]
            for w in W:
                v.append((np.mean(c[(model, r, info, a, w)]) - b["myopic"]) / (b["forward"] - b["myopic"]))
        out.append(np.mean(v))
    return np.array(out)
rng = np.random.default_rng(11)
res = {}
for model in ("luna", "sol"):
    for info in ("disclosed", "undisclosed"):
        pt = fi_curve(cells, model, info); bs = []
        for _ in range(nboot):
            c = {k: [v[i] for i in rng.integers(0, len(v), len(v))] for k, v in cells.items()}
            bs.append(fi_curve(c, model, info))
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        res[(model, info)] = (pt, lo, hi)
json.dump({f"{m}_{i}": [x.tolist() for x in v] for (m, i), v in res.items()}, open(outp + "_data.json", "w"))
BLUE, ORANGE, INK, MUTE, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, dpi=200)
names = {"luna": "gpt-6-luna (no reasoning)", "sol": "gpt-6.2-sol (medium reasoning)"}
for ax, model in zip(axes, ("luna", "sol")):
    ax.axhline(0, color=MUTE, lw=1, ls=(0, (4, 3))); ax.axhline(1, color=MUTE, lw=1, ls=(0, (4, 3)))
    for info, col, mk, lab in (("disclosed", BLUE, "o", "Rule disclosed"), ("undisclosed", ORANGE, "s", "Rule not disclosed")):
        pt, lo, hi = res[(model, info)]
        ax.fill_between(RH, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(RH, pt, color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.2, label=lab)
    ax.set_title(names[model], fontsize=10.5, color=INK, loc="left")
    ax.set_xticks(RH); ax.set_xlabel("Target adjustment speed ρ", fontsize=9.5, color=INK)
    ax.set_ylim(-0.15, 1.15); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors=MUTE, labelsize=9)
    ax.text(0.26, 1.03, "forward-looking benchmark", fontsize=8, color=MUTE, va="bottom")
    ax.text(0.26, 0.03, "myopic benchmark", fontsize=8, color=MUTE, va="bottom")
axes[0].set_ylabel("Foresight index", fontsize=9.5, color=INK)
axes[1].legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0.02, 0.38))
fig.text(0.01, 0.01, "Lines: means over productivity levels and wordings. Bands: 95% session-level bootstrap intervals (B = 1,000).", fontsize=7.8, color=MUTE)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(outp + ".png"); fig.savefig(outp + ".pdf")
for k, (pt, lo, hi) in res.items(): print(k, np.round(pt, 2))
