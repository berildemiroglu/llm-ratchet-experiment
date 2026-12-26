"""H4 language-model coder (Section 8 of the pre-registration).
Codes every decision that has a reasoning text, using the frozen dictionary (coding_dictionary.md) verbatim.
The coder sees only the reasoning text, never the effort, condition, model or round.
Writes h4_codes.jsonl (one line per decision: sid, t, R, raw). Resumable: decisions already coded are skipped.
Usage: python3 h4_code.py sessions.jsonl [--workers 12] [--mock] [--limit N]"""
import json, sys, re, os, time, threading, argparse
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument("sessions"); ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--mock", action="store_true"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default="h4_codes.jsonl")
a = ap.parse_args()
MODEL, EFFORT = "gpt-6-luna", "none"
DICT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "coding_dictionary.md")).read()
PROMPT = DICT + "\n\nReasoning text to code:\n\"\"\"\n@@TXT@@\n\"\"\"\n\nReturn only JSON of the form {\"R\": 0} or {\"R\": 1}."
S = [json.loads(l) for l in open(a.sessions)]
seen, items = set(), []
for s in S:
    if "failed_round" in s or len(s.get("hist", [])) != 20 or s["sid"].startswith("TEST-"): continue
    k = re.sub(r"-rerun\d+", "", s["sid"].split("-repl")[0])
    if k in seen: continue
    seen.add(k)
    for h in s["hist"]:
        if h.get("reasoning"): items.append((s["sid"], h["t"], h["reasoning"]))
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        r = json.loads(l)
        if r["R"] in (0, 1): done.add((r["sid"], r["t"]))
todo = [x for x in items if (x[0], x[1]) not in done]
if a.limit: todo = todo[:a.limit]
print(len(items), "decisions;", len(done), "already coded;", len(todo), "to code", flush=True)
client = None
if not a.mock:
    from openai import OpenAI
    client = OpenAI()
lock = threading.Lock(); n = [0]
def code(x):
    sid, t, txt = x
    raw, R = "", -1
    for k in range(60):
        try:
            if a.mock:
                raw = '{"R": %d}' % int(("future" in txt.lower()) and ("later" in txt.lower() or "next" in txt.lower()))
            else:
                r = client.responses.create(model=MODEL, input=PROMPT.replace("@@TXT@@", txt), reasoning={"effort": EFFORT})
                raw = r.output_text
            m = re.search(r'"R"\s*:\s*([01])', raw)
            if m: R = int(m.group(1)); break
        except Exception as ex:
            raw = f"API_ERROR {ex!r}"
            if k % 5 == 0: print("API error:", repr(ex)[:300], flush=True)
            time.sleep(min(60, 2 * 2 ** min(k, 5)))
    with lock:
        with open(a.out, "a") as f: f.write(json.dumps(dict(sid=sid, t=t, R=R, raw=raw)) + "\n")
        n[0] += 1
        if n[0] % 500 == 0: print(n[0], "/", len(todo), flush=True)
with ThreadPoolExecutor(a.workers) as ex: list(ex.map(code, todo))
print("done", flush=True)
