"""Runs INSIDE the sandbox: python -I run_predict.py /code /data/genome.fna
Prints one JSON line {"genes": [[start, end, strand], ...], "invalid": n, "seconds": t}."""
import json
import sys
import time
import traceback

real_stdout = sys.stdout
sys.stdout = sys.stderr          # agent prints must not corrupt the JSON
code_dir, fasta = sys.argv[1], sys.argv[2]
sys.path.insert(0, code_dir)
seq = "".join(l.strip() for l in open(fasta) if not l.startswith(">")).upper()
t0 = time.time()
try:
    from genefinder.predict import predict
    genes = predict(seq)
except BaseException:
    traceback.print_exc()
    sys.exit(1)
dt = time.time() - t0
out, bad = [], 0
for g in genes if isinstance(genes, (list, tuple)) else []:
    try:
        s, e, strand = g[0], g[1], g[2]
        if isinstance(s, int) and isinstance(e, int) and strand in ("+", "-") and 1 <= s < e <= len(seq):
            out.append([s, e, strand])
        else:
            bad += 1
    except Exception:
        bad += 1
if not isinstance(genes, (list, tuple)):
    print("predict() must return a list of (start, end, strand)", file=sys.stderr)
    sys.exit(1)
real_stdout.write(json.dumps({"genes": out, "invalid": bad, "seconds": round(dt, 2)}) + "\n")
