"""Registered H4 regression: e_it = a + b R_it + g'X_it + u_it, per model, SE clustered by session (two-sided test of b=0).
X: rho (categorical), information, framing (wording), productivity a (categorical), round.
Usage: python3 h4_reg.py sessions.jsonl h4_codes.jsonl"""
import json, re, sys, pandas as pd, statsmodels.formula.api as smf
S=[json.loads(l) for l in open(sys.argv[1])]
CODES={(r['sid'],r['t']):r['R'] for r in map(json.loads,open(sys.argv[2])) if r['R'] in (0,1)}
seen=set(); rows=[]
for s in S:
    if "failed_round" in s or len(s.get("hist",[]))!=20 or s["sid"].startswith("TEST-"): continue
    k=re.sub(r"-rerun\d+","",s["sid"].split("-repl")[0])
    if k in seen: continue
    seen.add(k)
    for h in s["hist"]:
        if (s["sid"],h["t"]) in CODES:
            rows.append(dict(sid=s["sid"],model=s["model"],rho=s["rho"],info=s["info"],a=s["a"],w=s["wording"],t=h["t"],e=h["e"],R=CODES[(s["sid"],h["t"])]))
D=pd.DataFrame(rows)
print(len(D),"decisions coded")
print(D.groupby(["model","info"]).R.agg(["mean","count"]).round(3))
out={}
for m,d in D.groupby("model"):
    f=smf.ols("e ~ R + C(rho) + C(info) + C(w) + C(a) + t",data=d).fit(cov_type="cluster",cov_kwds={"groups":pd.factorize(d.sid)[0]})
    ci=f.conf_int().loc["R"]
    print(m,"beta_R=%.3f se=%.3f p=%.4g CI=[%.3f,%.3f] n=%d"%(f.params["R"],f.bse["R"],f.pvalues["R"],ci[0],ci[1],len(d)))
    out[m]=dict(beta=f.params["R"],se=f.bse["R"],p=f.pvalues["R"])
json.dump(out,open("h4_result.json","w"))
