"""Agreement between the author and the language-model coder on the 300-decision sample (Section 8 of the pre-registration).
Usage: python3 h4_agreement.py h4_agreement_sample.csv"""
import csv, sys, numpy as np
R = list(csv.DictReader(open(sys.argv[1])))
def stats(a, b):
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    pi = (a.mean() + b.mean()) / 2; ac1 = (po - 2 * pi * (1 - pi)) / (1 - 2 * pi * (1 - pi))
    pos = 2 * ((a == 1) & (b == 1)).sum() / (a.sum() + b.sum()) if a.sum() + b.sum() else float("nan")
    neg = 2 * ((a == 0) & (b == 0)).sum() / ((a == 0).sum() + (b == 0).sum())
    return f"n={len(a)} agreement={po:.3f} kappa={kappa:.3f} AC1={ac1:.3f} positive={pos:.3f} negative={neg:.3f}"
A = np.array([int(r["author_R"]) for r in R]); M = np.array([int(r["llm_R"]) for r in R])
print("all:", stats(A, M))
for m in ("luna", "sol"):
    for i in ("disclosed", "undisclosed"):
        k = np.array([r["model"] == m and r["info"] == i for r in R])
        print(m, i, stats(A[k], M[k]))
