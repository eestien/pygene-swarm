"""Run the swarm.

python3 -I swarm.py --run NAME --agents 64 --minutes 480 --llm-url URL1,URL2,... \
    --sandboxes 32 --stagger 15 --max-tokens 3500 --compact-at 24000
Re-running with the same --run resumes (PRs, board, workspaces are reloaded).
"""
import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import sandbox  # noqa: E402
from agent import Agent  # noqa: E402
from board import Board  # noqa: E402
from gitserver import Events, GitServer  # noqa: E402


class HiddenEval:
    """Scores every new main on the hidden genomes. Results -> hidden_scores.jsonl."""

    def __init__(self, run_dir, gs, events):
        self.run_dir, self.gs, self.events = run_dir, gs, events
        self.path = os.path.join(run_dir, "hidden_scores.jsonl")
        self.q = queue.Queue()
        self.busy = False
        done = set()
        if os.path.exists(self.path):
            done = {json.loads(l)["commit"] for l in open(self.path) if l.strip()}
        if gs.main_commit not in done:
            self.q.put((gs.main_commit, None, gs.main_score))

    def on_merge(self, commit, pr):
        self.q.put((commit, pr["id"], pr.get("merged_score")))

    def worker(self, stop):
        while not stop.is_set() or not self.q.empty():
            try:
                commit, pid, dev = self.q.get(timeout=2)
            except queue.Empty:
                continue
            self.busy = True
            try:
                d = os.path.join(self.run_dir, "hidden", commit[:12])
                os.makedirs(d, exist_ok=True)
                arch = subprocess.run(["git", "--git-dir", self.gs.origin, "archive", commit, "genefinder"],
                                      capture_output=True, check=True).stdout
                subprocess.run(["tar", "-x", "-C", d], input=arch, check=True)
                subprocess.run(["chmod", "-R", "a+rX", d], check=True)
                res = {}
                ths = []
                for acc in config.HIDDEN_GENOMES:
                    t = threading.Thread(target=lambda a=acc: res.__setitem__(a, sandbox.evaluate(d, a)))
                    t.start()
                    ths.append(t)
                [t.join() for t in ths]
                scores = {a: {k: r.get(k) for k in ("score", "stop_f1", "exact_f1", "n_pred", "seconds", "error")
                              if k in r} for a, r in res.items()}
                ok = [r["score"] for r in res.values() if "score" in r]
                rec = {"t": round(time.time(), 1), "commit": commit, "pr": pid, "dev": dev,
                       "hidden_mean": round(sum(ok) / len(ok), 4) if len(ok) == len(res) else None,
                       "scores": scores}
                with open(self.path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                self.events.log("hidden_eval", commit=commit, pr=pid, dev=dev, hidden_mean=rec["hidden_mean"],
                                **{config.HIDDEN_GENOMES[a]: s.get("score") for a, s in scores.items()})
            except Exception as e:  # noqa
                self.events.log("error", where="hidden_eval", error=str(e)[:400])
            finally:
                self.busy = False


def write_status(path, args, start, deadline, gs, agents, hidden_path):
    try:
        _write_status(path, args, start, deadline, gs, agents, hidden_path)
    except Exception as e:  # never let status writing kill the run
        gs.events.log("error", where="status", error=str(e)[:300])


def _write_status(path, args, start, deadline, gs, agents, hidden_path):
    prs = gs.all_prs()
    counts = {}
    for p in prs:
        counts[p["status"]] = counts.get(p["status"], 0) + 1
    hidden = None
    if os.path.exists(hidden_path):
        lines = [l for l in open(hidden_path) if l.strip()]
        if lines:
            hidden = json.loads(lines[-1])
    st = {"run": args.run, "started": start, "deadline": deadline, "now": time.time(),
          "n_agents": len(agents), "main_score": gs.main_score, "seed_score": gs.seed_score,
          "main_commit": gs.main_commit, "pr_counts": counts, "hidden_last": hidden,
          "merge_queue": gs.queue.qsize(),
          "agents": {a.agent: dict(a.stats, tools=dict(a.stats["tools"]), alive=a.is_alive()) for a in agents}}
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--agents", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--llm-url", required=True)
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--sandboxes", type=int, default=16)
    ap.add_argument("--stagger", type=float, default=10)
    ap.add_argument("--max-tokens", type=int, default=3500)
    ap.add_argument("--compact-at", type=int, default=24000)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed-dir", default=None, help="starting repo (default: seed/)")
    args = ap.parse_args()

    os.umask(0o022)
    run_dir = os.path.join(config.RUNS, args.run)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "args.json"), "a") as f:
        f.write(json.dumps(dict(vars(args), t=time.time())) + "\n")
    sandbox.set_limit(args.sandboxes)
    events = Events(run_dir)
    roster = config.agent_roster(args.agents)
    board = Board(run_dir, [n for n, _ in roster])
    gs = GitServer(run_dir, board, events, sandbox.evaluate, seed_dir=args.seed_dir and os.path.abspath(args.seed_dir))
    gs.lanes = dict(roster)
    hidden = HiddenEval(run_dir, gs, events)
    gs.on_merge.append(hidden.on_merge)

    stop = threading.Event()
    hstop = threading.Event()

    def on_signal(sig, frame):
        print("\nstopping...", flush=True)
        stop.set()
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    start = time.time()
    deadline = start + args.minutes * 60
    events.log("run_start", args=vars(args), main=gs.main_score, commit=gs.main_commit)
    print(f"run {args.run}: main dev score {gs.main_score:.4f}, {args.agents} agents, until "
          f"{time.strftime('%H:%M', time.localtime(deadline))}", flush=True)
    threading.Thread(target=gs.merge_worker, daemon=True).start()
    threading.Thread(target=hidden.worker, args=(hstop,), daemon=True).start()

    urls = [u.strip().rstrip("/") for u in args.llm_url.split(",") if u.strip()]
    agents = []
    status_path = os.path.join(run_dir, "status.json")
    last_status = 0
    for i, (name, lane) in enumerate(roster):
        if stop.is_set():
            break
        a = Agent(name, lane, args.agents, urls[i % len(urls)], args, gs, board, events,
                  sandbox.evaluate, stop, deadline)
        agents.append(a)
        a.start()
        events.log("agent_start", agent=name, lane=lane, server=a.url)
        t_next = time.time() + args.stagger
        while time.time() < t_next and not stop.is_set():
            time.sleep(0.5)
            if time.time() - last_status > 5:
                write_status(status_path, args, start, deadline, gs, agents, hidden.path)
                last_status = time.time()
    while not stop.is_set() and time.time() < deadline:
        time.sleep(5)
        write_status(status_path, args, start, deadline, gs, agents, hidden.path)
    stop.set()
    print("waiting for agents to finish their current step...", flush=True)
    t_end = time.time() + 90
    for a in agents:
        a.join(timeout=max(0.1, t_end - time.time()))
    # let queued merges finish, then the hidden evals
    t_end = time.time() + 600
    while (gs.queue.qsize() or any(p["status"] == "approved" for p in gs.all_prs())) and time.time() < t_end:
        time.sleep(2)
    gs.stop.set()
    hstop.set()
    t_end = time.time() + 900
    time.sleep(3)
    while (not hidden.q.empty() or hidden.busy) and time.time() < t_end:
        time.sleep(2)
    write_status(status_path, args, start, deadline, gs, agents, hidden.path)
    events.log("run_end", main=gs.main_score, commit=gs.main_commit)
    print(f"done. main dev score {gs.seed_score:.4f} -> {gs.main_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
