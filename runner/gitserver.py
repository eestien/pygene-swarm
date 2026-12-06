"""Git server on the host: origin repo, agent workspaces, PRs, reviews, merge queue.

Rules:
  - A PR must beat main's dev score by more than MIN_IMPROVEMENT (checked at submit AND again
    after rebasing onto the current main at merge time).
  - It needs one approval from an agent other than the author.
  - Identical predictions to main or to another live/merged PR -> DUPLICATE.
  - After each merge, open PRs that no longer beat the new main are closed as stale.
  - Agents never run git; all git happens here.
"""
import json
import os
import queue
import shutil
import subprocess
import threading
import time

import config

LIVE = ("open", "approved")


class Events:
    def __init__(self, run_dir):
        self.path = os.path.join(run_dir, "events.jsonl")
        self.lock = threading.Lock()

    def log(self, type_, **kw):
        rec = {"t": round(time.time(), 2), "type": type_, **kw}
        with self.lock:
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")


def git(*args, cwd=None, env=None, check=True):
    e = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    if env:
        e.update(env)
    p = subprocess.run(["git", "-c", "user.name=swarm", "-c", "user.email=swarm@localhost",
                        "-c", "advice.detachedHead=false", *args],
                       cwd=cwd, env=e, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.strip()[:500]}")
    return p


class GitServer:
    def __init__(self, run_dir, board, events, evaluate, seed_dir=None):
        self.seed_dir = seed_dir or config.SEED
        self.run_dir = run_dir
        self.origin = os.path.join(run_dir, "origin.git")
        self.merger = os.path.join(run_dir, "merger")
        self.ws_root = os.path.join(run_dir, "agents")
        self.prs_path = os.path.join(run_dir, "prs.json")
        self.board, self.events, self.evaluate = board, events, evaluate
        self.lock = threading.RLock()
        self.queue = queue.Queue()
        self.on_merge = []
        self.lanes = {}            # agent -> lane, filled by swarm
        self.stop = threading.Event()
        self.prs = {}
        if os.path.exists(self.prs_path):
            self.prs = {int(k): v for k, v in json.load(open(self.prs_path)).items()}
        if not os.path.exists(self.origin):
            self._init_origin()
        if not os.path.exists(self.merger):
            git("clone", "-q", self.origin, self.merger)
        git("fetch", "-q", "origin", cwd=self.merger)
        git("reset", "-q", "--hard", "origin/main", cwd=self.merger)
        self.main_commit = self._rev(self.merger, "HEAD")
        r = self.evaluate(self.merger)
        if "error" in r:
            raise RuntimeError("main does not evaluate: " + r["error"])
        self.main_score, self.main_hash, self.main_eval = r["score"], r["pred_hash"], r
        self.seed_score = self.prs_meta_seed() or self.main_score
        for pid, pr in sorted(self.prs.items()):
            if pr["status"] == "approved":
                self.queue.put(pid)

    # ---------- setup ----------
    def _init_origin(self):
        git("init", "-q", "--bare", "-b", "main", self.origin)
        tmp = self.merger
        git("clone", "-q", self.origin, tmp)
        for item in os.listdir(self.seed_dir):
            src = os.path.join(self.seed_dir, item)
            dst = os.path.join(tmp, item)
            if os.path.isdir(src):
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            else:
                shutil.copy(src, dst)
        r = self.evaluate(tmp)
        git("add", "-A", cwd=tmp)
        git("commit", "-q", "-m", f"seed baseline\n\nDev-score: none -> {r.get('score')}", cwd=tmp)
        git("push", "-q", "origin", "HEAD:main", cwd=tmp)
        with open(os.path.join(self.run_dir, "seed_score.json"), "w") as f:
            json.dump(r, f)

    def prs_meta_seed(self):
        p = os.path.join(self.run_dir, "seed_score.json")
        return json.load(open(p)).get("score") if os.path.exists(p) else None

    @staticmethod
    def _rev(cwd, ref):
        return git("rev-parse", ref, cwd=cwd).stdout.strip()

    def save(self):
        with self.lock:
            tmp = self.prs_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.prs, f, indent=1)
            os.replace(tmp, self.prs_path)

    # ---------- workspaces ----------
    def workspace(self, agent):
        ws = os.path.join(self.ws_root, agent, "ws")
        if not os.path.exists(os.path.join(ws, ".git")):
            os.makedirs(os.path.dirname(ws), exist_ok=True)
            git("clone", "-q", self.origin, ws)
        return ws

    def snapshot(self, ws):
        """(tree_sha, diff_text) of genefinder/ + notes/ in the working tree vs HEAD."""
        idx = os.path.join(ws, ".git", "swarm-index")
        env = {"GIT_INDEX_FILE": idx}
        git("read-tree", "HEAD", cwd=ws, env=env)
        git("add", "-A", "--", "genefinder", "notes", cwd=ws, env=env)
        tree = git("write-tree", cwd=ws, env=env).stdout.strip()
        diff = git("diff", "--cached", "HEAD", cwd=ws, env=env).stdout
        return tree, diff

    def dirty(self, ws):
        return bool(git("status", "--porcelain", "--", "genefinder", "notes", cwd=ws).stdout.strip())

    def behind_main(self, ws):
        return self._rev(ws, "HEAD") != self.main_commit

    def pull_main(self, ws):
        git("fetch", "-q", "origin", cwd=ws)
        if self._rev(ws, "HEAD") == self._rev(ws, "origin/main"):
            return "Already up to date with main."
        if not self.dirty(ws):
            git("reset", "-q", "--hard", "origin/main", cwd=ws)
            return f"Workspace updated to the latest main (dev score {self.main_score:.4f})."
        git("stash", "push", "-q", "-u", "-m", "pull_main", "--", "genefinder", "notes", cwd=ws)
        git("reset", "-q", "--hard", "origin/main", cwd=ws)
        p = git("stash", "pop", cwd=ws, check=False)
        if p.returncode != 0:
            git("reset", "-q", "--hard", "origin/main", cwd=ws)
            git("clean", "-q", "-fd", "--", "genefinder", "notes", cwd=ws)
            return ("CONFLICT: your uncommitted changes conflict with the new main, so the workspace "
                    f"was reset to main (dev score {self.main_score:.4f}). Read the new code and "
                    "re-apply your idea on top of it.")
        return (f"Workspace updated to the latest main (dev score {self.main_score:.4f}); your "
                "uncommitted changes were re-applied. Run evaluate to check them.")

    def reset_workspace(self, ws):
        git("fetch", "-q", "origin", cwd=ws)
        git("reset", "-q", "--hard", "origin/main", cwd=ws)
        git("clean", "-q", "-fd", "--", "genefinder", "notes", cwd=ws)
        return f"Workspace reset to main (dev score {self.main_score:.4f})."

    # ---------- PRs ----------
    def _new_id(self):
        return max(self.prs, default=0) + 1

    def _dup_of(self, pred_hash, exclude=None):
        if pred_hash == self.main_hash:
            return "main"
        for pid, pr in self.prs.items():
            if pid != exclude and pr.get("pred_hash") == pred_hash and pr["status"] in LIVE + ("merged",):
                return f"PR #{pid} by {pr['author']}"
        return None

    def submit_pr(self, agent, title, description):
        ws = self.workspace(agent)
        tree, diff = self.snapshot(ws)
        if not diff.strip():
            return "Not submitted: your workspace has no changes compared to its base."
        for line in diff.splitlines():
            if line.startswith("+++ b/") and not line[6:].startswith(config.ALLOWED_DIRS):
                return f"Not submitted: {line[6:]} is outside genefinder/ and notes/."
        r = self.evaluate(ws)
        base = self._rev(ws, "HEAD")
        title = (title or "untitled").strip()[:120]
        with self.lock:
            pid = self._new_id()
            pr = {"id": pid, "author": agent, "lane": self.lanes.get(agent, "?"), "title": title,
                  "description": (description or "").strip()[:1500], "created": time.time(),
                  "base": base, "main_score_at_submit": self.main_score, "reviews": [],
                  "score": r.get("score"), "stop_f1": r.get("stop_f1"), "exact_f1": r.get("exact_f1"),
                  "pred_hash": r.get("pred_hash"), "diff": diff[:20000], "status": "open", "reason": ""}
            if "error" in r:
                pr.update(status="rejected", reason="error: " + r["error"][-300:])
                self.prs[pid] = pr
                self.events.log("pr_rejected", pr=pid, agent=agent, reason="error")
                self.save()
                return (f"PR #{pid} REJECTED: your code fails in the sandbox:\n{r['error'][-1500:]}")
            if r["score"] <= self.main_score + config.MIN_IMPROVEMENT:
                pr.update(status="rejected", reason=f"no improvement: {r['score']:.4f} vs main {self.main_score:.4f}")
                self.prs[pid] = pr
                self.events.log("pr_rejected", pr=pid, agent=agent, reason="no_improvement",
                                score=r["score"], main=self.main_score)
                self.save()
                return (f"PR #{pid} REJECTED: dev score {r['score']:.4f} does not beat main "
                        f"{self.main_score:.4f} by more than {config.MIN_IMPROVEMENT}.")
            dup = self._dup_of(r["pred_hash"])
            if dup:
                pr.update(status="duplicate", reason=f"same predictions as {dup}")
                self.prs[pid] = pr
                self.events.log("pr_duplicate", pr=pid, agent=agent, of=dup)
                self.save()
                return (f"PR #{pid} refused as DUPLICATE: it makes exactly the same predictions as {dup}. "
                        "Someone already did this; pull_main and try a different idea.")
            for old in self.prs.values():
                if old["author"] == agent and old["status"] in LIVE:
                    old.update(status="superseded", reason=f"replaced by PR #{pid}")
                    self.events.log("pr_superseded", pr=old["id"], by=pid)
            commit = git("commit-tree", tree, "-p", base, "-m", f"PR #{pid}: {title}", cwd=ws).stdout.strip()
            git("push", "-q", "-f", "origin", f"{commit}:refs/heads/pr/{pid}", cwd=ws)
            pr["commit"] = commit
            self.prs[pid] = pr
            self.save()
            gain = r["score"] - self.main_score
        self.events.log("pr_submitted", pr=pid, agent=agent, lane=pr["lane"], score=r["score"], gain=round(gain, 4))
        self.board.post("gitserver", "prs", f"PR #{pid} by {agent} ({pr['lane']}): {title} | dev {r['score']:.4f} "
                                             f"(+{gain:.4f} vs main). Needs one review: view_pr then review_pr.")
        for name, lane in self.lanes.items():
            if lane == "steward" and name != agent:
                self.board.notify(name, f"PR #{pid} by {agent} needs a review (dev {r['score']:.4f}, +{gain:.4f}).")
        return (f"PR #{pid} submitted: dev score {r['score']:.4f} (+{gain:.4f} vs main {self.main_score:.4f}). "
                "It needs one approval from another agent; ask in #prs. Keep working meanwhile.")

    def review(self, pid, reviewer, approve, comment):
        with self.lock:
            pr = self.prs.get(pid)
            if not pr:
                return f"No PR #{pid}."
            if pr["author"] == reviewer:
                return "You cannot review your own PR."
            if pr["status"] != "open":
                return f"PR #{pid} is {pr['status']}; nothing to review."
            pr["reviews"].append({"reviewer": reviewer, "approve": bool(approve),
                                  "comment": (comment or "")[:800], "t": time.time()})
            if approve:
                pr["status"] = "approved"
                self.queue.put(pid)
            self.save()
        self.events.log("pr_approved" if approve else "pr_changes_requested", pr=pid, agent=reviewer, author=pr["author"])
        verb = "approved" if approve else "requested changes on"
        self.board.notify(pr["author"], f"{reviewer} {verb} your PR #{pid}: {(comment or '')[:400]}")
        if approve:
            return f"Approved PR #{pid}. It is queued for merge (re-scored on the current main first)."
        return f"Requested changes on PR #{pid}. The author was notified."

    def merge_worker(self):
        while not self.stop.is_set():
            try:
                pid = self.queue.get(timeout=1)
            except queue.Empty:
                continue
            try:
                self._try_merge(pid)
            except Exception as e:  # keep the queue alive
                self.events.log("error", where="merge", pr=pid, error=str(e)[:500])
                try:
                    git("reset", "-q", "--hard", "origin/main", cwd=self.merger)
                except Exception:
                    pass

    def _reject(self, pr, reason, event="pr_rejected"):
        with self.lock:
            pr.update(status="rejected" if event == "pr_rejected" else "duplicate", reason=reason)
            self.save()
        self.events.log(event, pr=pr["id"], agent=pr["author"], reason=reason, stage="merge")
        self.board.notify(pr["author"], f"Your PR #{pr['id']} was NOT merged: {reason}. Run pull_main and rebuild your change on the new main.")
        self.board.post("gitserver", "prs", f"PR #{pr['id']} by {pr['author']} not merged: {reason}")

    def _try_merge(self, pid):
        with self.lock:
            pr = self.prs.get(pid)
            if not pr or pr["status"] != "approved":
                return
        m = self.merger
        git("fetch", "-q", "origin", "+refs/heads/*:refs/remotes/origin/*", cwd=m)
        git("reset", "-q", "--hard", "origin/main", cwd=m)
        git("clean", "-q", "-fdx", cwd=m)
        p = git("merge", "--squash", f"origin/pr/{pid}", cwd=m, check=False)
        if p.returncode != 0:
            git("reset", "-q", "--hard", "origin/main", cwd=m)
            return self._reject(pr, "merge conflict with the current main")
        if git("diff", "--cached", "--quiet", cwd=m, check=False).returncode == 0:
            git("reset", "-q", "--hard", "origin/main", cwd=m)
            return self._reject(pr, "no changes left after merging onto main")
        r = self.evaluate(m)
        if "error" in r:
            git("reset", "-q", "--hard", "origin/main", cwd=m)
            return self._reject(pr, "code fails after merging onto main: " + r["error"][-300:])
        if r["pred_hash"] == self.main_hash:
            git("reset", "-q", "--hard", "origin/main", cwd=m)
            return self._reject(pr, "same predictions as main", event="pr_duplicate")
        old = self.main_score
        if r["score"] <= old + config.MIN_IMPROVEMENT:
            git("reset", "-q", "--hard", "origin/main", cwd=m)
            return self._reject(pr, f"after merging onto the current main it scores {r['score']:.4f}, "
                                    f"main is {old:.4f}")
        reviewers = [rv["reviewer"] for rv in pr["reviews"] if rv["approve"]]
        msg = (f"PR #{pid}: {pr['title']} ({pr['author']}, {pr['lane']})\n\n"
               f"Approved-by: {', '.join(reviewers)}\nDev-score: {old:.4f} -> {r['score']:.4f}")
        git("commit", "-q", "-m", msg, cwd=m)
        git("push", "-q", "origin", "HEAD:main", cwd=m)
        commit = self._rev(m, "HEAD")
        stale = []
        with self.lock:
            self.main_commit, self.main_score, self.main_hash, self.main_eval = commit, r["score"], r["pred_hash"], r
            pr.update(status="merged", merged_score=r["score"], merged_commit=commit, merged_at=time.time())
            for o in self.prs.values():
                if o["status"] in LIVE and (o.get("score") or 0) <= r["score"] + config.MIN_IMPROVEMENT:
                    o.update(status="stale", reason=f"main moved to {r['score']:.4f} (PR #{pid})")
                    stale.append(o)
            self.save()
        self.events.log("pr_merged", pr=pid, agent=pr["author"], lane=pr["lane"], old=old,
                        new=r["score"], commit=commit, reviewers=reviewers)
        self.board.post("gitserver", "prs", f"MERGED PR #{pid} by {pr['author']} ({pr['lane']}): {pr['title']}. "
                                             f"main dev score {old:.4f} -> {r['score']:.4f}. Everyone: pull_main.")
        self.board.notify(pr["author"], f"Your PR #{pid} was MERGED (main {old:.4f} -> {r['score']:.4f}). "
                                        "Your workspace will be updated to the new main.")
        for o in stale:
            self.events.log("pr_stale", pr=o["id"], agent=o["author"], by=pid)
            self.board.notify(o["author"], f"Your PR #{o['id']} was closed as stale: main is now {r['score']:.4f} "
                                           f"after PR #{pid}. Run pull_main and rebuild on top.")
        for cb in self.on_merge:
            try:
                cb(commit, pr)
            except Exception as e:
                self.events.log("error", where="on_merge", error=str(e)[:300])

    # ---------- views ----------
    def list_prs(self, agent=None, limit=12):
        with self.lock:
            live = [p for p in self.prs.values() if p["status"] in LIVE]
            merged = [p for p in self.prs.values() if p["status"] == "merged"]
        lines = [f"main dev score: {self.main_score:.4f} (seed {self.seed_score:.4f}), merged PRs: {len(merged)}"]
        lines.append("Open PRs (need a review unless approved):" if live else "Open PRs: none")
        for p in sorted(live, key=lambda p: p["id"])[-limit:]:
            mine = " (yours)" if p["author"] == agent else ""
            lines.append(f"  #{p['id']} [{p['status']}] {p['author']}{mine} ({p['lane']}): {p['title']} | dev {p['score']:.4f}")
        if merged:
            lines.append("Recently merged:")
            for p in sorted(merged, key=lambda p: p.get("merged_at", 0))[-6:]:
                lines.append(f"  #{p['id']} {p['author']} ({p['lane']}): {p['title']} -> {p['merged_score']:.4f}")
        return "\n".join(lines)

    def view_pr(self, pid):
        with self.lock:
            p = self.prs.get(pid)
            if not p:
                return f"No PR #{pid}."
            revs = "; ".join(f"{r['reviewer']}: {'approve' if r['approve'] else 'changes'} {r['comment'][:200]}"
                             for r in p["reviews"]) or "none"
            head = (f"PR #{p['id']} by {p['author']} ({p['lane']}) [{p['status']}] {p['reason']}\n"
                    f"title: {p['title']}\ndescription: {p['description']}\n"
                    f"dev score {p['score']} (stop-F1 {p['stop_f1']}, exact-F1 {p['exact_f1']}); "
                    f"main now {self.main_score:.4f}\nreviews: {revs}\n--- diff ---\n")
            return head + p["diff"][:config.TOOL_RESULT_CHARS - len(head) - 50]

    def my_prs(self, agent):
        with self.lock:
            return [dict(p) for p in self.prs.values() if p["author"] == agent]

    def all_prs(self):
        with self.lock:
            return [dict(p) for p in self.prs.values()]
