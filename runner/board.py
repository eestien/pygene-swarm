"""Message board: channels, @mentions, per-agent notification queues.

Board(run_dir).post(author, channel, text) -> post dict
Board.read(channel=None, limit=15) -> list of posts
Board.notify(agent, text) / Board.pop_notifications(agent) -> list[str]
"""
import json
import os
import re
import threading
import time

CHANNELS = ("general", "prs", "coding", "starts", "overlaps", "orfs", "robustness", "steward")


class Board:
    def __init__(self, run_dir, agent_names=()):
        self.path = os.path.join(run_dir, "board.jsonl")
        self.lock = threading.Lock()
        self.posts = []
        self.names = set(agent_names)
        self.pending = {}
        if os.path.exists(self.path):
            for line in open(self.path):
                try:
                    self.posts.append(json.loads(line))
                except Exception:
                    pass

    def set_names(self, names):
        self.names = set(names)

    def post(self, author, channel, text):
        channel = channel.lstrip("#").strip().lower() or "general"
        if channel not in CHANNELS:
            channel = "general"
        text = text.strip()[:1500]
        with self.lock:
            p = {"id": len(self.posts) + 1, "t": round(time.time(), 1), "author": author,
                 "channel": channel, "text": text}
            self.posts.append(p)
            with open(self.path, "a") as f:
                f.write(json.dumps(p) + "\n")
        for m in set(re.findall(r"@([A-Za-z0-9_\-]+)", text)):
            if m in self.names and m != author:
                self.notify(m, f"@{author} mentioned you in #{channel}: {text[:400]}")
        return p

    def read(self, channel=None, limit=15):
        with self.lock:
            posts = [p for p in self.posts if channel in (None, "", "all") or p["channel"] == channel.lstrip("#")]
        return posts[-limit:]

    def notify(self, agent, text):
        with self.lock:
            self.pending.setdefault(agent, []).append(text)

    def pop_notifications(self, agent):
        with self.lock:
            return self.pending.pop(agent, [])

    def has_notifications(self, agent):
        with self.lock:
            return bool(self.pending.get(agent))

    @staticmethod
    def fmt(posts):
        if not posts:
            return "(no posts)"
        return "\n".join(f"[{p['id']}] #{p['channel']} {p['author']}: {p['text']}" for p in posts)
