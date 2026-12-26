"""H5 (exploratory): which updating weight maximizes the organization's payoff for LLM-like workers?
Follows Section 6 of the pre-registration. Usage: python3 h5.py sessions.jsonl MODEL [nboot]  (MODEL is luna or sol) [v]
Primary model: ordered logit of effort on rho (categorical), current target, round, productivity (categorical), framing,
fitted to the disclosed-rule data of one model. Simulation: rho grid {0,0.25,0.5,0.75,1}, 5,000 simulated workers per rho and
productivity level, 20 rounds, initial target 4, effort drawn from the fitted probabilities over the observed effort levels.
Payoff per worker-round: v*y - B*1[y >= H] (firm payoff), averaged equally over the five productivity levels.
The grid maximizer is reported for the point estimate, for every bootstrap replication (session-level resampling, refit and new
simulation) and for the myopic and forward-looking benchmark workers."""
import json, sys, re, numpy as np, pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel
from benchmark import simulate as bsim
GRID = [0.0, 0.25, 0.5, 0.75, 1.0]; AS = [-2, -1, 0, 1, 2]; B = 20.0; SIG = 2.0; T = 20; N = 5000
def design_rows(sessions):
    rows = []
    for s in sessions:
        for h in s["hist"]:
            rows.append((s["sid"], h["e"], s["rho"], h["H"], h["t"], s["a"], 1.0 if s["wording"] == "B" else 0.0))
    return pd.DataFrame(rows, columns=["sid", "e", "rho", "H", "t", "a", "fr"])
def X_of(rho, H, t, a, fr):
    cols = [H, t, fr] + [float(rho == r) for r in GRID[1:]] + [float(a == x) for x in AS[1:]]
    return np.column_stack(cols) if np.ndim(H) else np.array(cols)
def xmat(df):
    cols = [df.H, df.t, df.fr] + [(df.rho == r).astype(float) for r in GRID[1:]] + [(df.a == x).astype(float) for x in AS[1:]]
    return np.column_stack(cols)
def fit(df):
    levels = sorted(df.e.unique()); y = pd.Categorical(df.e, categories=levels, ordered=True)
    res = OrderedModel(y, xmat(df), distr="logit").fit(method="bfgs", disp=False, maxiter=500)
    k = xmat(df).shape[1]; beta = np.asarray(res.params[:k]); inc = np.asarray(res.params[k:])
    thr = np.cumsum(np.concatenate([[inc[0]], np.exp(inc[1:])]))
    return levels, beta, thr
def simulate_llm(levels, beta, thr, v, rng):
    pay = {}
    for rho in GRID:
        tot = []
        for a in AS:
            n = N; H = np.full(n, 4.0); fr = (np.arange(n) % 2).astype(float); acc = 0.0
            for t in range(1, T + 1):
                X = np.column_stack([H, np.full(n, t, float), fr] + [np.full(n, float(rho == r)) for r in GRID[1:]] + [np.full(n, float(a == x)) for x in AS[1:]])
                eta = X @ beta
                cdf = 1 / (1 + np.exp(-(thr[None, :] - eta[:, None])))
                cdf = np.concatenate([np.zeros((n, 1)), cdf, np.ones((n, 1))], axis=1)
                p = np.diff(cdf, axis=1); p /= p.sum(1, keepdims=True)
                u = rng.random(n)[:, None]; idx = (u > np.cumsum(p, axis=1)).sum(1).clip(0, len(levels) - 1)
                e = np.array(levels)[idx]
                y = a + e + rng.normal(0, SIG, n); hit = y >= H
                acc += np.mean(v * y - B * hit)
                H = (1 - rho) * H + rho * y
            tot.append(acc / T)
        pay[rho] = float(np.mean(tot))
    return pay
def bench_pay(mode, v, seed=1):
    pay = {}
    for rho in GRID:
        tot = []
        for a in AS:
            eff, y, tg, hit = bsim(rho, mode, T0=4.0 - a, n=N, d=1.0, seed=seed)
            tot.append(np.mean(v * (y + a) - B * hit))
        pay[rho] = float(np.mean(tot))
    return pay
def argmax(pay): return max(pay, key=lambda r: (pay[r], -r)) if False else max(GRID, key=lambda r: pay[r])
def main(path, model_id, nboot=500, v=6.0, seed=7):
    S = [json.loads(l) for l in open(path)]
    seen, T_ = set(), []
    for s in S:                       # first complete record per session identifier (deviation 4)
        if "failed_round" in s or len(s["hist"]) != 20 or s["sid"].startswith("TEST-") or re.sub(r"-rerun\d+", "", s["sid"].split("-repl")[0]) in seen:
            continue
        seen.add(re.sub(r"-rerun\d+", "", s["sid"].split("-repl")[0])); T_.append(s)
    S = [s for s in T_ if s["model"] == model_id and s["info"] == "disclosed"]
    print(f"{model_id}: {len(S)} complete disclosed sessions, v = {v}")
    rng = np.random.default_rng(seed); df = design_rows(S)
    pay = simulate_llm(*fit(df), v, rng); m_hat = argmax(pay)
    pm, pf = bench_pay("myopic", v), bench_pay("forward", v)
    print("payoff by rho  LLM-like:", {k: round(x, 3) for k, x in pay.items()})
    print("               myopic  :", {k: round(x, 3) for k, x in pm.items()})
    print("               forward :", {k: round(x, 3) for k, x in pf.items()})
    print(f"grid maximizer: LLM-like {m_hat}, myopic {argmax(pm)}, forward-looking {argmax(pf)}")
    sids = df.sid.unique(); groups = {k: g for k, g in df.groupby("sid")}; maxes = []
    for b in range(nboot):
        pick = rng.choice(sids, len(sids), replace=True)
        d = pd.concat([groups[k] for k in pick], ignore_index=True)
        try: maxes.append(argmax(simulate_llm(*fit(d), v, rng)))
        except Exception: continue
    mm = argmax(pm)
    print(f"bootstrap replications used: {len(maxes)}")
    print("distribution of the LLM-like grid maximizer:", {r: round(maxes.count(r) / len(maxes), 3) for r in GRID})
    print(f"share of replications with LLM-like maximizer <= myopic maximizer ({mm}): {np.mean([m <= mm for m in maxes]):.3f}")
if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 500, float(a[4]) if len(a) > 4 else 6.0)
