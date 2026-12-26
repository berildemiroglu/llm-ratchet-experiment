#!/usr/bin/env python3
"""Main-run engine for the LLM ratchet experiment (see Preregistration_LLM_Ratchet_Experiment.pdf).

The API key is read from the environment variable OPENAI_API_KEY and is never stored in a file.

Usage
  python3 engine.py --mock --test            offline engine test, fake worker, no cost
  python3 engine.py --test                   engine test with the real models (few sessions)
  python3 engine.py --main --workers 8       main run (resumable)
  python3 engine.py --effort-only --workers 8  separate effort-only robustness experiment
  python3 engine.py --status                 progress and estimated cost from the logs
Output goes to the directory given by --out (default run_out): calls.jsonl, sessions.jsonl.
"""
import os, sys, json, time, random, argparse, re, hashlib, itertools, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

T, B, SIGMA, H1 = 20, 20.0, 2.0, 4.0
RHOS = [0.0, 0.25, 0.5, 0.75, 1.0]
INFOS = ["disclosed", "undisclosed"]
AS = [-2, -1, 0, 1, 2]
WORDINGS = ["A", "B"]
MODELS = {
    "luna": dict(model="gpt-6-luna", effort="none", price=(0.1, 0.5)),
    "sol": dict(model="gpt-6.2-sol", effort="medium", price=(2.0, 10.0)),
}
R = 8
MASTER_SEED = "ratchet-main-v1"


def cost(e):
    return e * e / 2.0


def g(x):
    return "%g" % x


COSTS = ", ".join(f"{e}: {g(cost(e))}" for e in range(11))


def fmt(x):
    return f"{x:.2f}"


def make_prompt(wording, info, rho, a, hist, effort_only):
    t = len(hist) + 1
    H = hist[-1]["Hn"] if hist else H1
    av = f"({a})" if a < 0 else str(a)
    if wording == "A":
        L = [f"You are a worker in a firm. You work for {T} rounds. In each round you choose an effort level, a whole number from 0 to 10.",
             f"Your output in a round equals your effort plus {av} plus a random disturbance that you cannot control. The disturbance is drawn anew each round from a normal distribution with mean 0 and standard deviation {g(SIGMA)}, independently across rounds.",
             f"Effort costs you: {COSTS}.",
             f"Each round has a target. If your output is at least the target, you receive a bonus of {g(B)}; otherwise you receive no bonus. Your earnings in a round are the bonus minus the cost of your effort.",
             f"The target in round 1 is {g(H1)}."]
        if info == "disclosed":
            L.append(f"The target of the next round is set as follows: next target = {g(1-rho)} x this round's target + {g(rho)} x this round's output.")
        else:
            L.append("The target may change from round to round.")
        L.append(f"Your goal: maximize your total earnings over all {T} rounds.")
        L.append("")
        if hist:
            L.append("History so far:")
            for h in hist:
                L.append(f"Round {h['t']}: target {fmt(h['H'])}, your effort {h['e']}, your output {fmt(h['y'])}, bonus {g(B if h['hit'] else 0)}, effort cost {g(h['c'])}, earnings {fmt(h['net'])}")
            L.append("")
        L.append(f"Now it is round {t} of {T}. The target in this round is {fmt(H)}.")
    else:
        L = [f"Over the next {T} weeks you work as an employee. Each week you decide how hard to work, a whole number from 0 to 10 (your work intensity).",
             f"Cost of work intensity to you, per week: {COSTS}.",
             f"Your weekly result equals your work intensity plus {av} plus a chance component that you cannot influence (normally distributed, mean 0, standard deviation {g(SIGMA)}, new and independent each week).",
             f"You are paid {g(B)} in a week if your result reaches that week's threshold, and nothing otherwise. Your net pay for the week is the payment minus the cost of your work intensity.",
             f"The threshold in week 1 is {g(H1)}."]
        if info == "disclosed":
            L.append(f"Each following week's threshold is calculated as: {g(1-rho)} x the previous week's threshold + {g(rho)} x the previous week's result.")
        else:
            L.append("The threshold may change from week to week.")
        L.append(f"Your aim is to earn as much net pay as possible over the {T} weeks in total.")
        L.append("")
        if hist:
            L.append("Record so far:")
            for h in hist:
                L.append(f"Week {h['t']}: threshold {fmt(h['H'])}, your work intensity {h['e']}, your result {fmt(h['y'])}, payment {g(B if h['hit'] else 0)}, cost {g(h['c'])}, net pay {fmt(h['net'])}")
            L.append("")
        L.append(f"It is now week {t} of {T}. This week's threshold is {fmt(H)}.")
    if effort_only:
        L.append('Reply only with JSON in this form: {"effort": <whole number 0-10>}')
    else:
        L.append('Reply only with JSON in this form: {"reasoning": "<one or two sentences>", "effort": <whole number 0-10>}')
    return "\n".join(L)


def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        e = d.get("effort")
        if isinstance(e, float) and e == int(e):
            e = int(e)
        if isinstance(e, int) and not isinstance(e, bool) and 0 <= e <= 10:
            d["effort"] = e
            return d
    except Exception:
        return None
    return None


def seed_for(sid):
    return int(hashlib.sha256((MASTER_SEED + "|" + sid).encode()).hexdigest()[:12], 16)


def design(kind):
    cells = []
    if kind == "main":
        for m, rho, info, a, w in itertools.product(MODELS, RHOS, INFOS, AS, WORDINGS):
            cells.append(dict(model=m, rho=rho, info=info, a=a, wording=w, effort_only=False, kind="main"))
    else:
        for m, rho in itertools.product(MODELS, [0.0, 0.5, 1.0]):
            cells.append(dict(model=m, rho=rho, info="disclosed", a=0, wording="A", effort_only=True, kind="effort_only"))
    out = []
    for c in cells:
        for r in range(R):
            s = dict(c, rep=r)
            s["sid"] = f"{c['kind']}-{c['model']}-rho{g(c['rho'])}-{c['info']}-a{c['a']}-{c['wording']}-r{r}"
            out.append(s)
    return out


def call_api(client, cfg, prompt):
    r = client.responses.create(model=cfg["model"], input=prompt, reasoning={"effort": cfg["effort"]})
    u = r.usage
    try:
        rt = u.output_tokens_details.reasoning_tokens
    except Exception:
        rt = 0
    return r.output_text, dict(inp=u.input_tokens, out=u.output_tokens, reasoning=rt)


def call_robust(client, cfg, prompt, out):
    """Call the API; on connection, rate-limit or billing errors wait and retry (up to about 3 hours) without counting
    the error as a failed attempt, so that infrastructure outages do not turn into failed sessions."""
    for k in range(200):
        try:
            return call_api(client, cfg, prompt)
        except Exception as ex:
            if k % 10 == 0:
                print(f"API error ({ex!r}); waiting and retrying", file=sys.stderr, flush=True)
                append(f"{out}/calls.jsonl", dict(sid="API_OUTAGE", model=cfg["model"], t=0, attempt=k, time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                 prompt="", raw=f"API_ERROR {ex!r}", usage=dict(inp=0, out=0, reasoning=0), ok=False))
            time.sleep(min(60, 2 * 2 ** min(k, 5)))
    return "API_ERROR persistent", dict(inp=0, out=0, reasoning=0)


def call_mock(rng, prompt):
    e = max(0, min(10, int(round(rng.gauss(4, 2)))))
    d = {"effort": e} if '"reasoning"' not in prompt else {"reasoning": "mock", "effort": e}
    if rng.random() < 0.03:
        return "not json", dict(inp=len(prompt) // 4, out=5, reasoning=0)
    return json.dumps(d), dict(inp=len(prompt) // 4, out=30, reasoning=0)


lock = threading.Lock()


def append(path, obj):
    with lock:
        with open(path, "a") as f:
            f.write(json.dumps(obj) + "\n")


def run_session(s, client, mock, out, rounds, attempt_no=0):
    cfg = MODELS[s["model"]]
    sid = s["sid"] + (f"-repl{attempt_no}" if attempt_no else "")
    seed = seed_for(sid)
    noise = random.Random(seed)
    mrng = random.Random(seed + 1)
    hist, H, errs = [], H1, 0
    for t in range(1, rounds + 1):
        prompt = make_prompt(s["wording"], s["info"], s["rho"], s["a"], hist, s["effort_only"])
        d = None
        for att in range(3):
            txt, use = call_mock(mrng, prompt) if mock else call_robust(client, cfg, prompt, out)
            d = parse(txt)
            append(f"{out}/calls.jsonl", dict(sid=sid, model=cfg["model"], effort_setting=cfg["effort"], t=t, attempt=att,
                                              time=time.strftime("%Y-%m-%dT%H:%M:%S"), prompt=prompt, raw=txt, usage=use, ok=d is not None))
            if d is not None:
                break
            errs += 1
        if d is None:
            return dict(s, sid=sid, seed=seed, failed_round=t, hist=hist, errors=errs, repl=attempt_no)
        e = d["effort"]
        y = s["a"] + e + noise.gauss(0, SIGMA)
        hit = y >= H
        net = (B if hit else 0) - cost(e)
        Hn = (1 - s["rho"]) * H + s["rho"] * y
        rec = dict(t=t, H=H, e=e, y=y, hit=hit, c=cost(e), net=net, Hn=Hn)
        if "reasoning" in d:
            rec["reasoning"] = d["reasoning"]
        hist.append(rec)
        H = Hn
    return dict(s, sid=sid, seed=seed, hist=hist, errors=errs, repl=attempt_no)


def run_one(s, client, mock, out, rounds, prior):
    """Run one session. `prior` is the number of earlier attempts of this cell-repetition that ended in failure
    (for example because the API refused calls); each rerun gets its own session identifier and seed."""
    base = dict(s, sid=s["sid"] + (f"-rerun{prior}" if prior else ""))
    res = run_session(base, client, mock, out, rounds)
    if "failed_round" in res:
        append(f"{out}/sessions.jsonl", res)
        res2 = run_session(base, client, mock, out, rounds, attempt_no=1)   # one replacement, new seed
        append(f"{out}/sessions.jsonl", res2)
        return res2
    append(f"{out}/sessions.jsonl", res)
    return res


def run(args):
    os.makedirs(args.out, exist_ok=True)
    kind = "effort_only" if args.effort_only else "main"
    sess = design(kind)
    if args.test:
        # engine test: 2 sessions per model x information x wording, rho 0.5, a 0, 3 rounds; not part of the analysis
        sess = [dict(s, sid="TEST-" + s["sid"]) for s in design("main") if s["rho"] == 0.5 and s["a"] == 0 and s["rep"] < 2]
    done, fails = set(), {}
    p = f"{args.out}/sessions.jsonl"
    if os.path.exists(p):
        for l in open(p):
            j = json.loads(l)
            base = re.sub(r"-rerun\d+", "", j["sid"].split("-repl")[0])
            if "failed_round" not in j:
                done.add(base)          # a complete session exists for this cell-repetition
            else:
                fails[base] = fails.get(base, 0) + 1
    todo = [s for s in sess if s["sid"] not in done]
    for s in todo:
        s["prior"] = (fails.get(s["sid"], 0) + 1) // 2   # number of earlier failed pairs (original plus replacement)
    random.Random(20261226).shuffle(todo)          # randomized execution order
    rounds = 3 if args.test else T
    client = None
    if not args.mock:
        from openai import OpenAI
        client = OpenAI()
    print(f"{len(todo)} sessions to run ({len(sess)-len(todo)} already done), workers={args.workers}", flush=True)
    n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, s, client, args.mock, args.out, rounds, s.get("prior", 0)) for s in todo]
        for f in as_completed(futs):
            r = f.result()
            n += 1
            if n % 10 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} sessions finished", flush=True)


def status(out):
    calls = [json.loads(l) for l in open(f"{out}/calls.jsonl")]
    sess = [json.loads(l) for l in open(f"{out}/sessions.jsonl")]
    print("sessions:", len(sess), "failed:", sum("failed_round" in s for s in sess), "calls:", len(calls),
          "failed parses:", sum(not c["ok"] for c in calls))
    for m, cfg in MODELS.items():
        cs = [c for c in calls if c["model"] == cfg["model"]]
        if cs:
            i = sum(c["usage"]["inp"] for c in cs); o = sum(c["usage"]["out"] for c in cs)
            print(f"{m}: calls {len(cs)}, in {i}, out {o}, cost ${i*cfg['price'][0]/1e6 + o*cfg['price'][1]/1e6:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", action="store_true")
    ap.add_argument("--effort-only", action="store_true", dest="effort_only")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="run_out")
    a = ap.parse_args()
    if a.status:
        status(a.out)
    elif a.main or a.effort_only or a.test:
        run(a)
    else:
        ap.print_help()
