"""Run an agent's gene finder in a locked-down Docker container and score it on the host.

evaluate(code_dir, genome="dev") -> dict
  code_dir must contain genefinder/. genome is "dev" or a hidden accession.
  Result: score fields (see score.py) + seconds, pred_hash, breakdown (dev only), or "error".
"""
import hashlib
import json
import os
import subprocess
import threading
import time
import uuid

import config
import score as scoring

IMAGE = "python:3.12-slim"
_sem = threading.BoundedSemaphore(16)
_cache = {}
_cache_lock = threading.Lock()
_truth = {}


def set_limit(n):
    global _sem
    _sem = threading.BoundedSemaphore(n)


def genome_paths(genome):
    if genome == "dev":
        genome = config.DEV_GENOME
        d = config.DATA_DEV
    else:
        d = config.DATA_HIDDEN
    return os.path.join(d, genome + ".fna"), os.path.join(d, genome + ".tsv")


def tree_hash(code_dir):
    h = hashlib.sha256()
    root = os.path.join(code_dir, "genefinder")
    for dp, dns, fns in sorted(os.walk(root)):
        dns[:] = sorted(d for d in dns if d != "__pycache__")
        for fn in sorted(fns):
            if fn.endswith(".pyc"):
                continue
            p = os.path.join(dp, fn)
            h.update(os.path.relpath(p, root).encode() + b"\0")
            with open(p, "rb") as f:
                h.update(f.read() + b"\0")
    return h.hexdigest()


def _run_container(code_dir, fasta, timeout):
    name = "swarm-sbx-" + uuid.uuid4().hex[:12]
    cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "--read-only",
           "--cpus", "1", "--memory", "1g", "--memory-swap", "1g", "--pids-limit", "64",
           "--security-opt", "no-new-privileges", "--cap-drop", "ALL", "--user", "65534:65534",
           "-e", "PYTHONDONTWRITEBYTECODE=1", "--tmpfs", "/tmp:rw,size=64m",
           "-v", f"{os.path.abspath(os.path.join(code_dir, 'genefinder'))}:/code/genefinder:ro",
           "-v", f"{config.RUN_PREDICT}:/run_predict.py:ro",
           "-v", f"{os.path.abspath(fasta)}:/data/genome.fna:ro",
           IMAGE, "python", "-I", "/run_predict.py", "/code", "/data/genome.fna"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return None, f"TIMEOUT: predict() took longer than {timeout} s"
    if p.returncode != 0:
        err = (p.stderr or "")[-2500:]
        if p.returncode == 137:
            err += "\n(killed: probably out of memory, limit 1 GB)"
        return None, err.strip() or f"exit code {p.returncode}"
    try:
        return json.loads(p.stdout.strip().splitlines()[-1]), None
    except Exception:
        return None, "could not parse sandbox output: " + (p.stdout or "")[-500:]


def evaluate(code_dir, genome="dev", timeout=None, use_cache=True):
    if not os.path.isdir(os.path.join(code_dir, "genefinder")):   # docker would create it as root
        return {"error": "no genefinder/ directory"}
    key = (tree_hash(code_dir), genome)
    if use_cache:
        with _cache_lock:
            if key in _cache:
                return dict(_cache[key], cached=True)
    fasta, tsv = genome_paths(genome)
    if timeout is None:
        timeout = config.DEV_TIMEOUT if genome == "dev" else config.HIDDEN_TIMEOUT
    t0 = time.time()
    with _sem:
        out, err = _run_container(code_dir, fasta, timeout)
    if err:
        res = {"error": err, "wall": round(time.time() - t0, 1)}
    else:
        if tsv not in _truth:
            _truth[tsv] = scoring.load_truth(tsv)
        genes = [tuple(g) for g in out["genes"]]
        res = scoring.score(genes, _truth[tsv])
        res["seconds"] = out["seconds"]
        res["invalid"] = out["invalid"]
        res["pred_hash"] = hashlib.sha256(json.dumps(sorted(genes)).encode()).hexdigest()[:16]
        if genome == "dev":
            res["breakdown"] = scoring.breakdown(genes, _truth[tsv])
    with _cache_lock:
        _cache[key] = res
    return dict(res)
