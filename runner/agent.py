"""One agent: an LLM tool-calling loop pinned to one server."""
import json
import os
import threading
import time
import urllib.error
import urllib.request

import config
from tools import ToolBox, tool_specs

TOOLS = tool_specs()


class Agent(threading.Thread):
    def __init__(self, name, lane, n_agents, url, opts, gs, board, events, evaluate, stop_event, deadline):
        super().__init__(name=name, daemon=True)
        self.agent, self.lane, self.n, self.url = name, lane, n_agents, url
        self.opts, self.gs, self.board, self.events = opts, gs, board, events
        self.stop, self.deadline = stop_event, deadline
        self.dir = os.path.join(gs.ws_root, name)
        os.makedirs(self.dir, exist_ok=True)
        self.tb = ToolBox(name, lane, config.LANES[lane]["file"], gs, board, evaluate, events, stop_event)
        self.transcript = open(os.path.join(self.dir, "transcript.jsonl"), "a")
        self.stats = {"lane": lane, "server": url, "state": "starting", "steps": 0, "llm_calls": 0, "bad": 0,
                      "no_tool": 0, "truncated": 0, "errors": 0, "resets": 0, "prompt_tokens": 0,
                      "completion_tokens": 0, "llm_seconds": 0.0, "last_tool": "", "tools": {}}
        self.messages = []
        self.last_digest = time.time()
        self.synced_main = None
        self.consec_fail = 0
        self.last_error = ""

    # ---------- bookkeeping ----------
    def log(self, rec):
        rec["t"] = round(time.time(), 2)
        self.transcript.write(json.dumps(rec) + "\n")
        self.transcript.flush()

    def reset(self, why):
        sys_msg = config.system_prompt(self.agent, self.lane, self.n)
        if why == "start":
            user = ("Begin. Start with your first task. Use list_files and read_file to look at the code."
                    if not os.path.exists(os.path.join(self.tb.ws, "notes", f"{self.agent}.md"))
                    else "You are resuming after a restart. Check status, read_board and list_prs, then continue.")
        else:
            self.stats["resets"] += 1
            self.events.log("context_reset", agent=self.agent, why=why)
            recent = "\n".join(f"  - {t}({a}) -> {r}" for t, a, r in self.tb.history[-10:]) or "  none"
            note = os.path.join(self.tb.ws, "notes", f"{self.agent}.md")
            notes = open(note).read()[-1500:] if os.path.exists(note) else "(none yet)"
            user = (f"Your context was reset ({why}). Your situation now:\n{self.tb.t_status()}\n"
                    f"Your recent tool calls:\n{recent}\nYour notes:\n{notes}\n"
                    "Continue your work. Re-read the code you are changing before editing it.")
        self.messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]
        self.log({"role": "reset", "why": why, "content": user})

    def digest(self):
        """Notifications every NOTIFY_EVERY seconds (immediately for news about your own PR)."""
        pending = self.board.pop_notifications(self.agent)
        urgent = any("your PR" in p or "Your PR" in p or "mentioned you" in p for p in pending)
        due = time.time() - self.last_digest >= config.NOTIFY_EVERY
        if not (urgent or due):
            for p in pending:      # put them back for later
                self.board.notify(self.agent, p)
            return None
        self.last_digest = time.time()
        live = [p for p in self.gs.all_prs() if p["status"] == "open" and p["author"] != self.agent]
        lane_posts = self.board.read(self.lane, 3) + self.board.read("general", 2)
        lines = [f"[Notifications] main dev score {self.gs.main_score:.4f}; "
                 f"{len(live)} open PR(s) by others await review."]
        lines += [f"- {p}" for p in pending]
        if lane_posts:
            lines.append("Recent board posts:\n" + self.board.fmt(lane_posts[-4:]))
        return "\n".join(lines)

    def autosync(self):
        if self.synced_main == self.gs.main_commit:
            return
        ws = self.tb.ws
        merged_mine = any(p["status"] == "merged" and p.get("merged_commit") == self.gs.main_commit
                          for p in self.gs.my_prs(self.agent))
        if self.synced_main is None or merged_mine or not self.gs.dirty(ws):
            if self.gs.behind_main(ws):
                msg = self.gs.pull_main(ws)
                self.log({"role": "autosync", "content": msg})
            self.synced_main = self.gs.main_commit

    # ---------- LLM ----------
    def chat(self):
        body = {"model": self.opts.model, "messages": self.messages, "tools": TOOLS,
                "max_tokens": self.opts.max_tokens, "temperature": self.opts.temperature,
                "top_p": 0.95, "top_k": 20}
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=900) as r:
            resp = json.load(r)
        dt = time.time() - t0
        u = resp.get("usage") or {}
        self.stats["llm_calls"] += 1
        self.stats["llm_seconds"] += dt
        self.stats["prompt_tokens"] = u.get("prompt_tokens", 0)
        self.stats["completion_tokens"] += u.get("completion_tokens", 0)
        ch = resp["choices"][0]
        self.events.log("llm_call", agent=self.agent, server=self.url, seconds=round(dt, 2),
                        prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                        finish=ch.get("finish_reason"))
        return ch

    def step(self):
        self.stats["steps"] += 1
        self.autosync()
        note = self.digest()
        if note:
            if self.messages[-1]["role"] == "user":
                self.messages[-1]["content"] += "\n\n" + note
            else:
                self.messages.append({"role": "user", "content": note})
            self.log({"role": "user", "content": note})
        self.stats["state"] = "llm"
        try:
            ch = self.chat()
            self.consec_fail = 0
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            return self.fail(f"HTTP {e.code}: {detail}", context=e.code == 400)
        except Exception as e:  # noqa
            return self.fail(f"{type(e).__name__}: {str(e)[:300]}")
        msg = ch.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        calls = msg.get("tool_calls") or []
        self.log({"role": "assistant", "content": content, "reasoning": reasoning, "tool_calls": calls,
                  "finish": ch.get("finish_reason")})
        if not calls:
            if "<tool_call>" in content or "<function=" in content:
                self.stats["bad"] += 1
                self.events.log("bad_tool_call", agent=self.agent)
                nudge = "Your tool call was malformed. Call exactly one tool with valid arguments."
            elif ch.get("finish_reason") == "length":
                self.stats["truncated"] += 1
                self.consec_fail += 1
                nudge = ("Your reply was cut off because it was too long. Think briefly, then call one tool. "
                         "Use replace_text for small edits; never rewrite whole files.")
            else:
                self.stats["no_tool"] += 1
                nudge = "Continue by calling a tool (e.g. evaluate, list_prs, read_board, or edit your file)."
            self.messages.append({"role": "assistant", "content": content[-2000:]})
            self.messages.append({"role": "user", "content": nudge})
            if self.consec_fail >= 3:
                self.consec_fail = 0
                self.reset("3 cut-off replies in a row")
            return
        clean_calls, results = [], []
        for c in calls[:3]:
            fn = c.get("function") or {}
            name = fn.get("name", "")
            raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")
            except Exception as e:  # noqa
                self.stats["bad"] += 1
                self.events.log("bad_tool_call", agent=self.agent, tool=name)
                clean_calls.append({"id": c.get("id", "x"), "type": "function",
                                    "function": {"name": name, "arguments": "{}"}})
                results.append((c.get("id", "x"), f"ERROR: arguments were not valid JSON ({e}). Try again."))
                continue
            clean_calls.append({"id": c.get("id", "x"), "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}})
            self.stats["state"] = name
            self.stats["last_tool"] = name
            self.stats["tools"][name] = self.stats["tools"].get(name, 0) + 1
            t0 = time.time()
            out = self.tb.call(name, args)
            self.events.log("tool", agent=self.agent, tool=name, seconds=round(time.time() - t0, 2),
                            ok=not out.startswith("ERROR"))
            results.append((c.get("id", "x"), out))
        self.messages.append({"role": "assistant", "content": content[-1000:], "tool_calls": clean_calls})
        for cid, out in results:
            self.messages.append({"role": "tool", "tool_call_id": cid, "content": out})
            self.log({"role": "tool", "id": cid, "content": out})
        if self.stats["prompt_tokens"] > self.opts.compact_at:
            self.reset(f"context reached {self.stats['prompt_tokens']} tokens")

    def fail(self, err, context=False):
        self.stats["errors"] += 1
        self.consec_fail += 1
        self.last_error = err
        self.events.log("error", agent=self.agent, where="llm", error=err)
        self.log({"role": "error", "content": err})
        if context or self.consec_fail >= 3:
            self.consec_fail = 0
            self.reset("LLM errors: " + err[:80])
        time.sleep(min(60, 5 * self.consec_fail + 2))

    def run(self):
        try:
            self.reset("start")
            while not self.stop.is_set() and time.time() < self.deadline:
                try:
                    self.step()
                except Exception as e:  # noqa
                    self.stats["errors"] += 1
                    self.events.log("error", agent=self.agent, where="step", error=f"{type(e).__name__}: {str(e)[:400]}")
                    time.sleep(5)
        finally:
            self.stats["state"] = "stopped"
            self.transcript.close()
