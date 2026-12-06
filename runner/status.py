"""python3 -I status.py RUN  -> agents, PRs, tool use, LLM latency, hidden scores."""
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402


def main(run):
    d = os.path.join(config.RUNS, run)
    st = json.load(open(os.path.join(d, "status.json")))
    now = time.time()
    el = (min(now, st["deadline"]) - st["started"]) / 60
    print(f"run {run}: {st['n_agents']} agents, {el:.0f} min elapsed, "
          f"{max(0, st['deadline'] - now) / 60:.0f} min left (status {now - st['now']:.0f}s old)")
    print(f"main dev score {st['seed_score']:.4f} -> {st['main_score']:.4f}   PRs {st['pr_counts']}   "
          f"merge queue {st['merge_queue']}")
    ag = st["agents"]
    print(f"\n{'agent':<15}{'lane':<11}{'state':<15}{'steps':>6}{'llm':>6}{'bad':>5}{'notool':>7}{'cut':>5}"
          f"{'err':>5}{'reset':>6}{'ctx':>7}{'s/call':>7}")
    for n, a in ag.items():
        spc = a["llm_seconds"] / a["llm_calls"] if a["llm_calls"] else 0
        print(f"{n:<15}{a['lane']:<11}{a['state'][:14]:<15}{a['steps']:>6}{a['llm_calls']:>6}{a['bad']:>5}"
              f"{a['no_tool']:>7}{a['truncated']:>5}{a['errors']:>5}{a['resets']:>6}{a['prompt_tokens']:>7}{spc:>7.1f}")
    tools = Counter()
    for a in ag.values():
        tools.update(a["tools"])
    calls = sum(a["llm_calls"] for a in ag.values())
    secs = sum(a["llm_seconds"] for a in ag.values())
    toks = sum(a["completion_tokens"] for a in ag.values())
    print(f"\nLLM calls {calls}, mean latency {secs / max(1, calls):.1f}s, completion tokens {toks}"
          f" ({toks / max(1, el * 60):.0f} tok/s overall)")
    print("tool use:", dict(tools.most_common()))
    errs = Counter()
    ev = os.path.join(d, "events.jsonl")
    for line in open(ev):
        if '"type": "error"' in line:
            e = json.loads(line)
            errs[(e.get("where"), e.get("error", "")[:90])] += 1
    print("errors:", dict(errs.most_common(5)) if errs else "none")
    prs = json.load(open(os.path.join(d, "prs.json"))) if os.path.exists(os.path.join(d, "prs.json")) else {}
    merged = sorted((p for p in prs.values() if p["status"] == "merged"), key=lambda p: p["merged_at"])
    if merged:
        print("\nmerged:")
        for p in merged:
            print(f"  #{p['id']:<4} {(p['merged_at'] - st['started']) / 60:6.0f} min  {p['author']:<14}"
                  f"{p['lane']:<11}{p['merged_score']:.4f}  {p['title'][:60]}")
    hp = os.path.join(d, "hidden_scores.jsonl")
    if os.path.exists(hp):
        print("\nhidden scores (" + ", ".join(config.HIDDEN_GENOMES.values()) + ", mean):")
        for l in open(hp):
            r = json.loads(l)
            s = [r["scores"][a].get("score") for a in config.HIDDEN_GENOMES]
            print(f"  {r['commit'][:8]} PR {str(r['pr']):<5} dev {r['dev']}  " +
                  "  ".join(f"{x if x is not None else 'ERR':<7}" for x in s) + f"  mean {r['hidden_mean']}")


if __name__ == "__main__":
    main(sys.argv[1])
