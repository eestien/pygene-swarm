"""Export the runs into docs/index.html (replaces the /*DATA*/.../*END*/ block).

Only the llama.cpp Q4 runs (3 agents each) and the one-shot seed attempts. Every number on the report page comes
from here, so re-run this to refresh the page while runs are in progress.
"""
import bisect
import json
import os
import re
import sys
import time
from collections import Counter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "runner"))
R = os.environ.get("SWARM_RUNS", os.path.join(ROOT, "runs"))   # run logs are not part of the repo
DATA_DIR = os.environ.get("SWARM_DATA", os.path.join(ROOT, "data"))   # built by tools/fetch_data.sh
HTML = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "index.html")
GROUPS = {
    "orf100": [("orf100-0p8b-q40", "0.8B"), ("orf100-4b-q4km", "4B"), ("orf100-9b-q4km", "9B")],
}
G = [("NC_000913.3", "ec"), ("NC_007795.1", "sa"), ("NC_002516.2", "pa")]
SEED_ROUNDS = [("round1-28k", "Round 1 · thinking on · 28k"), ("round2-64k-thinking", "Round 2 · thinking on · 64k"),
               ("", "Round 3 · thinking off · 64k")]
SEED_MODELS = [("qwen-0p8b-q40", "0.8B"), ("qwen-4b-q4km", "4B"), ("qwen-9b-q4km", "9B")]


def anonymise(text, names):
    for name, label in names.items():
        text = re.sub(rf"@?\b{re.escape(name)}\b", label, text, flags=re.I)
    return text


def final_dev_eval(run_dir):
    """Match counts of the team's final version on the test genome; evaluated once in the sandbox, then cached."""
    cache = os.path.join(run_dir, "final_eval.json")
    if not os.path.exists(cache):
        import subprocess, tempfile, sandbox
        d = tempfile.mkdtemp(prefix="final-", dir="/tmp")
        arch = subprocess.run(["git", "--git-dir", os.path.join(run_dir, "origin.git"), "archive", "main", "genefinder"],
                              capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", d], input=arch, check=True)
        subprocess.run(["chmod", "-R", "a+rX", d], check=True)
        r = sandbox.evaluate(d, use_cache=False)
        json.dump({k: r.get(k) for k in ("score", "stop_f1", "exact_f1", "n_pred", "n_true", "stop_tp", "exact_tp", "breakdown")},
                  open(cache, "w"))
    return json.load(open(cache))


def ntrue(acc):
    return sum(1 for _ in open(os.path.join(DATA_DIR, "hidden", acc + ".tsv")))


def hidden_counts(row):
    """Per hidden genome: recall/precision of stops and exact genes from the logged F1 values and prediction counts."""
    out = {}
    for acc, _k in G:
        sc = row["scores"][acc]
        nt, npred = ntrue(acc), sc["n_pred"]
        stp, etp = round(sc["stop_f1"] * (npred + nt) / 2), round(sc["exact_f1"] * (npred + nt) / 2)
        out[acc] = {"n_true": nt, "n_pred": npred, "stop_tp": stp, "exact_tp": etp}
    return out


def reason(p):
    r = p.get("reason", "")
    if p["status"] == "merged":
        return "merged"
    if p["status"] == "duplicate":
        return "duplicate"
    if p["status"] in ("stale", "superseded"):
        return "overtaken"
    if p["status"] in ("open", "approved"):
        return "open"
    if r.startswith("error") or "code fails" in r:
        return "code fails"
    if "conflict" in r:
        return "conflict"
    return "not better"


def export(run, label):
    d = os.path.join(R, run)
    start = None
    toks = calls = evals = bad = notool = 0
    tok_at = []                     # (time, cumulative completion tokens)
    pre_at = []                     # (time, cumulative new prompt tokens the model had to read)
    pre = 0
    last_prompt = {}
    for line in open(os.path.join(d, "events.jsonl")):
        e = json.loads(line)
        t = e["type"]
        if t == "run_start" and start is None:
            start = e["t"]
        elif t == "llm_call":
            calls += 1
            toks += e.get("completion_tokens") or 0
            tok_at.append((e["t"], toks))
            a, pt = e.get("agent"), e.get("prompt_tokens") or 0
            prev = last_prompt.get(a)
            pre += pt - prev if prev is not None and pt >= prev else pt   # llama.cpp re-reads only what changed
            last_prompt[a] = pt
            pre_at.append((e["t"], pre))
        elif t == "context_reset":
            last_prompt.pop(e.get("agent"), None)
        elif t == "evaluate":
            evals += 1
        elif t == "bad_tool_call":
            bad += 1
    st = json.load(open(os.path.join(d, "status.json")))
    notool = sum(a.get("no_tool", 0) for a in st["agents"].values())
    prs = json.load(open(os.path.join(d, "prs.json")))
    names = {name: f"Agent {k + 1}" for k, name in enumerate(st["agents"])}   # roster order
    merged = {p["merged_commit"]: p for p in prs.values() if p["status"] == "merged"}
    traj = []
    for l in open(os.path.join(d, "hidden_scores.jsonl")):
        h = json.loads(l)
        p = merged.get(h["commit"])
        m = 0.0 if h["pr"] is None else ((p["merged_at"] - start) / 60 if p else None)
        if m is None:
            continue
        t_abs = start + m * 60
        i = bisect.bisect_right([x[0] for x in tok_at], t_abs)
        row = {"m": round(m, 1), "dev": h["dev"], "hm": h["hidden_mean"], "pr": h["pr"],
               "tok": tok_at[i - 1][1] if i else 0, "pre": pre_at[i - 1][1] if i else 0,
               "title": anonymise((p or {}).get("title", "seed")[:110], names), "lane": (p or {}).get("lane", ""),
               "author": names.get((p or {}).get("author", ""), ""),
               "desc": anonymise(" ".join(((p or {}).get("description") or "").split())[:420], names),
               "files": sorted({anonymise(l[6:], {k: v.lower().replace(" ", "-") for k, v in names.items()})
                                for l in (p or {}).get("diff", "").splitlines() if l.startswith("+++ b/")})}
        for acc, k in G:
            row[k] = h["scores"][acc]["score"]
        traj.append(row)
    traj.sort(key=lambda r: r["m"])
    finished = time.time() > st["deadline"] + 60
    hrows = [json.loads(l) for l in open(os.path.join(d, "hidden_scores.jsonl"))]
    final_hidden = hidden_counts(next(h for h in reversed(hrows) if h["commit"] in merged or h["pr"] is None))
    start_hidden = hidden_counts(hrows[0])
    return {"id": run, "label": label, "traj": traj, "tokens": toks, "prefill": pre, "calls": calls, "evals": evals,
            "final_dev": final_dev_eval(d), "final_hidden": final_hidden, "start_hidden": start_hidden,
            "bad_calls": bad, "no_tool": notool, "merged": len(merged), "submitted": len(prs),
            "outcomes": dict(Counter(reason(p) for p in prs.values())),
            "merged_lanes": dict(Counter(p["lane"] for p in merged.values())),
            "finished": finished, "end_m": round(min(480.0, (min(time.time(), st["deadline"]) - start) / 60), 1),
            "ends_at": time.strftime("%H:%M UTC", time.gmtime(st["deadline"]))}


def outcome(chk):
    why = chk.get("why", "")
    if chk.get("ok"):
        return "runs"
    if why.startswith("no files"):
        return "cut off" if "length" in why else "no code"
    if "TIMEOUT" in why or "out of memory" in why:
        return "too slow"
    if "no genes" in why:
        return "0 genes"
    return "crash"


def seed_attempts():
    out = []
    for rdir, rlabel in SEED_ROUNDS:
        for mid, mlabel in SEED_MODELS:
            cells = []
            for k in range(1, 6):
                f = os.path.join(R, "seeds", rdir, mid, f"attempt-{k}", "check.json")
                if os.path.exists(f):
                    chk = json.load(open(f))
                    last = [l for l in chk.get("why", "").strip().splitlines() if l.strip()]
                    cells.append({"k": k, "outcome": outcome(chk), "detail": (last[-1] if last else "")[:120]})
            out.append({"round": rlabel, "model": mlabel, "attempts": cells})
    return out


data = {"generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "groups": {g: [export(*r) for r in rs] for g, rs in GROUPS.items()}}
seed = json.load(open(os.path.join(R, GROUPS["orf100"][0][0], "seed_score.json")))   # the starting code, evaluated at run start
data["seed_eval"] = {k: seed.get(k) for k in ("score", "stop_f1", "exact_f1", "n_pred", "n_true", "stop_tp", "exact_tp", "breakdown")}
s = open(HTML).read()
blob = "/*DATA*/" + json.dumps(data, separators=(",", ":")) + "/*END*/"
s = re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _m: blob, s, flags=re.S)   # function: insert literally
open(HTML, "w").write(s)
print("exported", {g: [(r["id"], r["merged"], r["finished"], r["end_m"]) for r in rs] for g, rs in data["groups"].items()},
      len(s), "bytes")
