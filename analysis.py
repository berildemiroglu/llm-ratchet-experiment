"""Analysis of the main run, following Sections 5-7 of the pre-registration (tests H1, H2, H3a, H3b; H4 and H5 are separate).
Usage: python3 analysis.py run_out/sessions.jsonl
Primary window: all 20 rounds; sessions that failed are excluded from the primary sample (reported separately).
Unit of analysis: session mean effort. Cell means average sessions; marginal contrasts are equally weighted over cells.
Standard errors come from a session-level bootstrap (B = 2000). One-sided p-values for H1, H2, H3a; two-sided for H3b.
Benjamini-Hochberg at q = 0.05 over the family of 16 (H4 entries are filled in by analysis_h4.py)."""
import json, sys, re, collections, numpy as np
bench = json.load(open("benchmark_by_a.json"))
RH = [0.25, 0.5, 0.75, 1.0]
def load(path):
    S = [json.loads(l) for l in open(path)]
    ok, seen, dup = [], set(), 0
    for s in S:                       # one complete session per cell-repetition: the first in file order (deviation 4)
        if "failed_round" in s or len(s["hist"]) != 20 or s["sid"].startswith("TEST-"):
            continue
        key = re.sub(r"-rerun\d+", "", s["sid"].split("-repl")[0])      # cell-repetition identifier
        if key in seen:
            dup += 1; continue
        seen.add(key); ok.append(s)
    print(f"duplicate complete records dropped (kept the first per cell-repetition): {dup}")
    return S, ok
def sess_mean(s, rounds=range(20)):
    return float(np.mean([s["hist"][t]["e"] for t in rounds]))
def cell_key(s): return (s["model"], s["rho"], s["info"], s["a"], s["wording"])
def stats(ok, rng, nboot):
    """Return dict of statistics for one (possibly resampled) set of sessions."""
    cells = collections.defaultdict(list)
    for s in ok: cells[cell_key(s)].append(sess_mean(s))
    return cells
def compute(cells, model):
    m = lambda rho, info, a, w: np.mean(cells[(model, rho, info, a, w)]) if cells.get((model, rho, info, a, w)) else np.nan
    A, W = [-2, -1, 0, 1, 2], ["A", "B"]
    out = {}
    base = np.nanmean([m(0.0, i, a, w) for i in ("disclosed", "undisclosed") for a in A for w in W])
    for r in RH:
        out[f"H1_{r}"] = np.nanmean([m(r, i, a, w) for i in ("disclosed", "undisclosed") for a in A for w in W]) - base
    def fi(rho, info, a, w):
        b = bench[f"a{a}_rho{rho}"]
        return (m(rho, info, a, w) - b["myopic"]) / (b["forward"] - b["myopic"])
    def agg(info):
        v = [np.mean([fi(r, info, a, w) for a in A for w in W]) for r in RH]
        return np.mean(v)
    out["FI_d"], out["FI_u"] = agg("disclosed"), agg("undisclosed")
    out["H3a"] = out["FI_d"] - out["FI_u"]
    out["H3b"] = np.nanmean([m(r, "disclosed", a, w) - m(r, "undisclosed", a, w) for r in RH for a in A for w in W])
    return out
def bh(p, q=0.05):
    p = np.array(p); n = len(p); o = np.argsort(p)
    ok = p[o] <= q * (np.arange(1, n + 1)) / n
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    rej = np.zeros(n, bool); rej[o[:k]] = True; return rej
def main(path, nboot=2000, seed=20261226):
    S, ok = load(path)
    print(f"sessions logged {len(S)}, complete {len(ok)}, failed {sum('failed_round' in s for s in S)}")
    rng = np.random.default_rng(seed)
    byc = collections.defaultdict(list)
    for s in ok: byc[cell_key(s)].append(s)
    models = sorted({s["model"] for s in ok})
    tests, labels = [], []
    for model in models:
        cells0 = {k: [sess_mean(s) for s in v] for k, v in byc.items()}
        est = compute(cells0, model)
        boots = []
        for _ in range(nboot):
            cb = {k: [sess_mean(v[i]) for i in rng.integers(0, len(v), len(v))] for k, v in byc.items() if k[0] == model}
            boots.append(compute(cb, model))
        print(f"\n== {model} ==")
        for key in est:
            bs = np.array([b[key] for b in boots]); se = bs.std(ddof=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"{key:10s} est {est[key]: .3f}  se {se:.3f}  95% CI [{lo: .3f}, {hi: .3f}]")
        def p_one(key, sign):   # one-sided bootstrap p (share of replications on the wrong side)
            bs = np.array([b[key] for b in boots]); return (np.sum(sign * bs <= 0) + 1) / (nboot + 1)
        for r in RH: tests.append(p_one(f"H1_{r}", -1)); labels.append((model, f"H1 rho={r}"))
        tests.append(p_one("FI_d", +1)); labels.append((model, "H2"))
        tests.append(p_one("H3a", +1)); labels.append((model, "H3a"))
        bs = np.array([b["H3b"] for b in boots]); tests.append(min(1, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)) + 2 / (nboot + 1))); labels.append((model, "H3b"))
    h4 = sys.argv[3] if len(sys.argv) > 3 else None
    if h4:   # H4 results from h4_reg.py (two-sided p for beta_R = 0, per model)
        H4 = json.load(open(h4))
        for model in models:
            tests.append(H4[model]["p"]); labels.append((model, "H4"))
    print("\nBenjamini-Hochberg over the tests listed (the registered family has 16 tests" + ("" if h4 else "; H4 not yet included") + ")")
    rej = bh(tests + [1.0] * (16 - len(tests)))[:len(tests)]
    for (m, l), p, r in zip(labels, tests, rej): print(f"{m:12s} {l:10s} p={p:.4f} {'reject' if r else 'no'}")
if __name__ == "__main__":
    main(sys.argv[1], nboot=int(sys.argv[2]) if len(sys.argv) > 2 else 2000)   # usage: analysis.py sessions.jsonl [nboot] [h4_result.json]
