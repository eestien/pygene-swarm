"""Tools the agents can call. ToolBox(agent).call(name, args) -> str."""
import os
import re
import time

import config

S = lambda **props: {"type": "object", "properties": props,  # noqa: E731
                     "required": [k for k, v in props.items() if not v.pop("optional", False)]}
STR = lambda d, optional=False: {"type": "string", "description": d, "optional": optional}  # noqa: E731
INT = lambda d, optional=False: {"type": "integer", "description": d, "optional": optional}  # noqa: E731


def _spec(name, desc, params):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


def tool_specs():
    return [
        _spec("list_files", "List the repository files with their line counts.", S()),
        _spec("read_file", "Read a file as plain text. Optionally only lines start_line..end_line (1-based).",
              S(path=STR("e.g. genefinder/starts.py"), start_line=INT("first line", True), end_line=INT("last line", True))),
        _spec("replace_text", "Replace an exact, unique piece of text in a file (copy it exactly from read_file, "
                              "with its indentation). Use this for all edits.",
              S(path=STR("file to edit"), old=STR("exact existing text"), new=STR("replacement text"))),
        _spec("write_file", "Create or overwrite a whole file. Only for new or very small files; prefer replace_text.",
              S(path=STR("file path under genefinder/ or notes/"), content=STR("full file content"))),
        _spec("show_diff", "Show your uncommitted changes compared to the main you started from.", S()),
        _spec("evaluate", "Run your workspace's gene finder on the dev genome in the sandbox and return the score, "
                          "the comparison with main, and an error breakdown.", S()),
        _spec("submit_pr", "Submit your workspace changes as a pull request. Needs a score that beats main.",
              S(title=STR("short title"), description=STR("what you changed and why, with scores"))),
        _spec("list_prs", "List open PRs, recently merged PRs, and main's score.", S()),
        _spec("view_pr", "Show a PR: description, scores, reviews and diff.", S(pr_id=INT("PR number"))),
        _spec("review_pr", "Review another agent's PR. decision is 'approve' or 'request_changes'.",
              S(pr_id=INT("PR number"), decision=STR("approve | request_changes"), comment=STR("short review"))),
        _spec("pull_main", "Update your workspace to the latest main, keeping your uncommitted changes if possible.", S()),
        _spec("reset_workspace", "Discard all your changes and reset your workspace to the latest main.", S()),
        _spec("post_message", "Post on the message board. Channels: general, prs, coding, starts, overlaps, orfs, "
                              "robustness, steward. Mention agents with @name.",
              S(channel=STR("channel name"), text=STR("message"))),
        _spec("read_board", "Read recent message board posts, optionally of one channel.",
              S(channel=STR("channel name, or 'all'", True), limit=INT("how many posts (default 15)", True))),
        _spec("status", "Your situation: lane, main score, your PRs, your workspace changes, last evaluation.", S()),
        _spec("wait", "Wait up to `seconds` (max 180) for notifications, e.g. while your PR awaits review.",
              S(seconds=INT("seconds to wait"))),
    ]


LINE_PREFIX = re.compile(r"^\s*\d+\s*(\||:|\t|→)\s?")


def strip_line_numbers(text):
    lines = text.split("\n")
    nonempty = [l for l in lines if l.strip()]
    if nonempty and sum(bool(LINE_PREFIX.match(l)) for l in nonempty) >= 0.8 * len(nonempty):
        return "\n".join(LINE_PREFIX.sub("", l, count=1) for l in lines)
    return text


class ToolBox:
    def __init__(self, agent, lane, lane_file, gs, board, evaluate, events, stop_event):
        self.agent, self.lane, self.lane_file = agent, lane, lane_file
        self.gs, self.board, self.evaluate_fn, self.events = gs, board, evaluate, events
        self.stop = stop_event
        self.ws = gs.workspace(agent)
        self.last_eval = None
        self.last_post = 0.0
        self.history = []          # (tool, short args, first line of result)

    # ---------- helpers ----------
    def _path(self, path, write=False):
        p = os.path.normpath((path or "").strip().strip("`'\"")).lstrip("/")
        if p.startswith("..") or p.startswith(".git") or p in ("", "."):
            raise ValueError(f"invalid path {path!r}")
        if write:
            own_note = p.startswith(f"notes/{self.agent}")
            if not (p.startswith("genefinder/") or own_note):
                raise ValueError(f"you may only write files under genefinder/ or notes/{self.agent}.md")
            if not p.endswith((".py", ".md", ".txt", ".json", ".tsv")):
                raise ValueError("allowed file types: .py .md .txt .json .tsv")
        full = os.path.realpath(os.path.join(self.ws, p))
        if not full.startswith(os.path.realpath(self.ws) + os.sep):
            raise ValueError(f"invalid path {path!r}")
        return p, full

    def _check_and_write(self, p, full, content):
        if len(content.encode()) > config.MAX_FILE_BYTES:
            return f"ERROR: file would be larger than {config.MAX_FILE_BYTES} bytes."
        if p.endswith(".py"):
            try:
                compile(content, p, "exec")
            except SyntaxError as e:
                lines = content.split("\n")
                ctx = "\n".join(lines[max(0, (e.lineno or 1) - 3):(e.lineno or 1) + 2])
                return (f"ERROR: edit refused, it would make {p} invalid Python: {e.msg} at line {e.lineno}:\n{ctx}\n"
                        "The file is unchanged.")
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(content)
        os.chmod(full, 0o644)
        return None

    # ---------- dispatch ----------
    def call(self, name, args):
        fn = getattr(self, "t_" + name, None)
        if fn is None:
            return f"ERROR: unknown tool {name!r}."
        try:
            out = fn(**args)
        except TypeError as e:
            out = f"ERROR: bad arguments for {name}: {e}"
        except ValueError as e:
            out = f"ERROR: {e}"
        except Exception as e:  # noqa
            out = f"ERROR: {type(e).__name__}: {str(e)[:400]}"
        out = str(out)
        if len(out) > config.TOOL_RESULT_CHARS:
            out = out[:config.TOOL_RESULT_CHARS] + "\n...[truncated]"
        short = ", ".join(f"{k}={str(v)[:40]!r}" for k, v in args.items() if k not in ("content", "new", "old"))
        self.history.append((name, short, out.split("\n", 1)[0][:160]))
        self.history = self.history[-20:]
        return out

    # ---------- tools ----------
    def t_list_files(self):
        out = []
        for top in ("README.md", "genefinder", "notes"):
            full = os.path.join(self.ws, top)
            files = [full] if os.path.isfile(full) else [
                os.path.join(dp, f) for dp, dns, fs in os.walk(full) for f in fs if "__pycache__" not in dp]
            for f in sorted(files):
                n = sum(1 for _ in open(f, errors="replace"))
                out.append(f"{os.path.relpath(f, self.ws)}  ({n} lines)")
        return "\n".join(out)

    def t_read_file(self, path, start_line=None, end_line=None):
        p, full = self._path(path)
        if not os.path.isfile(full):
            return f"ERROR: {p} does not exist. Use list_files."
        lines = open(full, errors="replace").read().split("\n")
        if start_line or end_line:
            a = max(1, int(start_line or 1))
            b = min(len(lines), int(end_line or len(lines)))
            return f"[{p} lines {a}-{b} of {len(lines)}]\n" + "\n".join(lines[a - 1:b])
        text = "\n".join(lines)
        if len(text) > config.TOOL_RESULT_CHARS - 200:
            keep, size = [], 0
            for l in lines:
                size += len(l) + 1
                if size > config.TOOL_RESULT_CHARS - 300:
                    break
                keep.append(l)
            return (f"[{p}: showing lines 1-{len(keep)} of {len(lines)}; use start_line/end_line for the rest]\n"
                    + "\n".join(keep))
        return text

    def t_replace_text(self, path, old, new):
        p, full = self._path(path, write=True)
        if not os.path.isfile(full):
            return f"ERROR: {p} does not exist."
        text = open(full).read()
        old2, new2 = old, new
        n = text.count(old2)
        if n == 0:
            old2, new2 = strip_line_numbers(old), strip_line_numbers(new)
            n = text.count(old2)
        if n == 0 and old2.strip():
            stripped = old2.strip("\n")
            if text.count(stripped) == 1:
                old2, n = stripped, 1
                new2 = new2.strip("\n")
        if n == 0:
            return (f"ERROR: the old text was not found in {p}. Copy it exactly from read_file "
                    "(same indentation, no line numbers), or use a shorter unique piece.")
        if n > 1:
            return f"ERROR: the old text appears {n} times in {p}; include more surrounding lines to make it unique."
        content = text.replace(old2, new2, 1)
        err = self._check_and_write(p, full, content)
        if err:
            return err
        line = content[:content.find(new2)].count("\n") + 1 if new2 else 0
        return f"OK: replaced text in {p} (now {content.count(chr(10)) + 1} lines, change starts at line {line}). Run evaluate."

    def t_write_file(self, path, content):
        p, full = self._path(path, write=True)
        content = strip_line_numbers(content)
        err = self._check_and_write(p, full, content)
        return err or f"OK: wrote {p} ({content.count(chr(10)) + 1} lines)."

    def t_show_diff(self):
        _, diff = self.gs.snapshot(self.ws)
        return diff or "No changes."

    def t_evaluate(self):
        r = self.evaluate_fn(self.ws)
        self.events.log("evaluate", agent=self.agent, score=r.get("score"), error="error" in r)
        main = self.gs.main_score
        if "error" in r:
            self.last_eval = {"error": r["error"][-300:]}
            return f"Your code FAILED in the sandbox:\n{r['error'][-2500:]}"
        self.last_eval = {k: r[k] for k in ("score", "stop_f1", "exact_f1")}
        gain = r["score"] - main
        beats = gain > config.MIN_IMPROVEMENT
        b = r["breakdown"]
        moved = "" if not self.gs.behind_main(self.ws) else " (main has moved since your workspace base: consider pull_main)"
        return (f"dev score {r['score']:.4f} (stop-F1 {r['stop_f1']:.4f}, exact-F1 {r['exact_f1']:.4f}); "
                f"main {main:.4f}{moved} -> {gain:+.4f}, {'BEATS main: you can submit_pr' if beats else 'does not beat main'}.\n"
                f"predicted {r['n_pred']} genes, true {r['n_true']}, runtime {r['seconds']} s.\n"
                f"Of genes whose stop you found: start right {b['stop_found_start_right']}, start too far upstream "
                f"{b['stop_found_start_too_far_upstream']}, too far downstream {b['stop_found_start_too_far_downstream']}.\n"
                f"False genes {b['false_genes']} ({b['false_genes_shorter_than_300nt']} shorter than 300 nt); "
                f"missed genes {b['missed_genes']} ({b['missed_genes_shorter_than_300nt']} shorter than 300 nt).")

    def t_submit_pr(self, title, description=""):
        out = self.gs.submit_pr(self.agent, title, description)
        return out

    def t_list_prs(self):
        return self.gs.list_prs(self.agent)

    def t_view_pr(self, pr_id):
        return self.gs.view_pr(int(str(pr_id).lstrip("#")))

    def t_review_pr(self, pr_id, decision, comment=""):
        d = str(decision).lower()
        approve = d.startswith("approv") or d in ("yes", "true", "lgtm", "accept")
        return self.gs.review(int(str(pr_id).lstrip("#")), self.agent, approve, comment)

    def t_pull_main(self):
        return self.gs.pull_main(self.ws)

    def t_reset_workspace(self):
        return self.gs.reset_workspace(self.ws)

    def t_post_message(self, channel, text):
        wait = int(self.last_post + config.POST_EVERY - time.time())
        if wait > 0:
            return f"Not posted: you can post once every {config.POST_EVERY} s; try again in {wait} s."
        self.last_post = time.time()
        p = self.board.post(self.agent, channel, text)
        self.events.log("post", agent=self.agent, channel=p["channel"])
        return f"Posted #{p['id']} in #{p['channel']}."

    def t_read_board(self, channel=None, limit=15):
        return self.board.fmt(self.board.read(channel, min(int(limit or 15), 30)))

    def t_status(self):
        mine = self.gs.my_prs(self.agent)[-5:]
        prs = "\n".join(f"  #{p['id']} [{p['status']}] {p['title']} dev {p['score']} {p['reason']}" for p in mine) or "  none"
        _, diff = self.gs.snapshot(self.ws)
        changed = [l[6:] for l in diff.splitlines() if l.startswith("+++ b/")]
        return (f"You are {self.agent}, lane {self.lane} (your file: {self.lane_file}).\n"
                f"main dev score {self.gs.main_score:.4f} (seed {self.gs.seed_score:.4f}).\n"
                f"Your workspace: {'changed files: ' + ', '.join(changed) if changed else 'no changes'}"
                f"{'; based on an OLD main (pull_main)' if self.gs.behind_main(self.ws) else ''}.\n"
                f"Your last evaluate: {self.last_eval}\nYour PRs:\n{prs}")

    def t_wait(self, seconds=60):
        end = time.time() + max(5, min(int(seconds or 60), 180))
        while time.time() < end and not self.stop.is_set():
            if self.board.has_notifications(self.agent):
                return "Notifications arrived."
            time.sleep(2)
        return "Waited; no notifications."
