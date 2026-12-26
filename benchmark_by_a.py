"""Benchmark mean efforts by baseline productivity a and rho (Appendix B of the pre-registration).
Output y = a + e + noise and initial target 4 are equivalent to initial target 4 - a with output e + noise.
No discounting (d = 1), 3,000 simulated workers per cell. Run: python3 benchmark_by_a.py"""
import json
from benchmark import simulate
out = {}
for a in [-2, -1, 0, 1, 2]:
    for rho in [0.25, 0.5, 0.75, 1.0]:
        r = {}
        for mode in ["myopic", "forward"]:
            eff, y, tg, hit = simulate(rho, mode, T0=4.0 - a, n=3000, d=1.0)
            r[mode] = float(eff.mean())
        out[f"a{a}_rho{rho}"] = r
        print(a, rho, round(r["myopic"], 2), round(r["forward"], 2), round(abs(r["forward"] - r["myopic"]), 2), flush=True)
json.dump(out, open("benchmark_by_a.json", "w"), indent=1)
