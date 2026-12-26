"""Additional Luna decisions (Section 8 of the pre-registration): the model has fewer than 30 positive references in the 300-decision sample,
so 100 further decisions flagged R = 1 by the language-model coder are drawn at random for the author to code (blind to effort).
They are reported separately and are not pooled into the agreement measure.
Usage: python3 h4_extra_sample.py sessions.jsonl h4_codes.jsonl h4_sample_key.csv [seed]"""
import json, sys, re, csv, random
sess, codes, key = sys.argv[1:4]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 20261227
used = {(r["sid"], int(r["round"])) for r in csv.DictReader(open(key))}
C = {}
for l in open(codes):
    r = json.loads(l); C[(r["sid"], r["t"])] = r["R"]
seen, pool = set(), []
for s in map(json.loads, open(sess)):
    if "failed_round" in s or len(s.get("hist", [])) != 20 or s["sid"].startswith("TEST-") or s["model"] != "luna": continue
    k = re.sub(r"-rerun\d+", "", s["sid"].split("-repl")[0])
    if k in seen: continue
    seen.add(k)
    for h in s["hist"]:
        if h.get("reasoning") and C.get((s["sid"], h["t"])) == 1 and (s["sid"], h["t"]) not in used:
            pool.append((s["sid"], h["t"], s["info"], h["reasoning"]))
rng = random.Random(seed); pick = rng.sample(pool, 100)
with open("h4_luna_extra_blind.csv", "w", newline="") as fb, open("h4_luna_extra_key.csv", "w", newline="") as fk:
    wb, wk = csv.writer(fb), csv.writer(fk); wb.writerow(["id", "reasoning", "R"]); wk.writerow(["id", "sid", "round", "info"])
    for i, (sid, t, info, txt) in enumerate(pick): wb.writerow([i, txt, ""]); wk.writerow([i, sid, t, info])
print(len(pool), "eligible;", len(pick), "drawn")
