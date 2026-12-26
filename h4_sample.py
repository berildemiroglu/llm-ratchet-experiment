"""H4 coding sample (Section 8 of the pre-registration).
Draws, for each model and information condition, 75 decisions at random from all eligible decisions (complete sessions,
non-test, with a reasoning text), and writes
  h4_sample_blind.csv  : decision id and reasoning text only (for the author; effort and condition hidden)
  h4_sample_key.csv    : decision id with session, round, model, condition (kept apart until coding is done)
Usage: python3 h4_sample.py sessions.jsonl [seed]"""
import json, sys, re, csv, random
path = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261227
S = [json.loads(l) for l in open(path)]
seen, T_ = set(), []
for s in S:                           # first complete record per session identifier (deviation 4)
    if "failed_round" in s or len(s["hist"]) != 20 or s["sid"].startswith("TEST-") or re.sub(r"-rerun\d+", "", s["sid"].split("-repl")[0]) in seen:
        continue
    seen.add(re.sub(r"-rerun\d+", "", s["sid"].split("-repl")[0])); T_.append(s)
S = T_
pool = {}
for s in S:
    for h in s["hist"]:
        if h.get("reasoning"):
            pool.setdefault((s["model"], s["info"]), []).append((s["sid"], h["t"], h["reasoning"]))
rng = random.Random(seed); rows = []
for key in sorted(pool):
    for sid, t, txt in rng.sample(pool[key], 75): rows.append((key, sid, t, txt))
rng.shuffle(rows)
with open("h4_sample_blind.csv", "w", newline="") as fb, open("h4_sample_key.csv", "w", newline="") as fk:
    wb, wk = csv.writer(fb), csv.writer(fk)
    wb.writerow(["id", "reasoning", "R"]); wk.writerow(["id", "sid", "round", "model", "info"])
    for i, (key, sid, t, txt) in enumerate(rows):
        wb.writerow([i, txt, ""]); wk.writerow([i, sid, t, key[0], key[1]])
print(len(rows), "decisions written")
