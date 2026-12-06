"""Turn raw NCBI FASTA + GFF3 into data/dev and data/hidden.

Output per genome:
  <acc>.fna   one-record FASTA (uppercase, 80 cols)
  <acc>.tsv   one CDS per line: start<TAB>end<TAB>strand   (1-based, inclusive, start < end)

Kept CDS: single interval, not pseudo, not crossing the origin, length % 3 == 0, ends in a stop.
"""
import os
import sys
from collections import defaultdict

DEV = ["NC_000907.1"]
HIDDEN = ["NC_000913.3", "NC_007795.1", "NC_002516.2"]
STOPS = {"TAA", "TAG", "TGA"}
COMP = str.maketrans("ACGTN", "TGCAN")


def read_fasta(path):
    seq = []
    with open(path) as f:
        for line in f:
            if not line.startswith(">"):
                seq.append(line.strip())
    return "".join(seq).upper()


def read_cds(path):
    """Return list of (start, end, strand) for usable CDS, plus count of all CDS ids."""
    parts = defaultdict(list)
    pseudo = set()
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        cols = line.rstrip("\n").split("\t")
        if len(cols) < 9 or cols[2] != "CDS":
            continue
        attrs = dict(kv.split("=", 1) for kv in cols[8].split(";") if "=" in kv)
        cid = attrs.get("ID", f"{cols[3]}-{cols[4]}-{cols[6]}")
        parts[cid].append((int(cols[3]), int(cols[4]), cols[6]))
        if attrs.get("pseudo") == "true" or "pseudo" in attrs:
            pseudo.add(cid)
    genes = []
    for cid, segs in parts.items():
        if cid in pseudo or len(segs) != 1:
            continue
        genes.append(segs[0])
    return genes, len(parts)


def revcomp(s):
    return s.translate(COMP)[::-1]


def main(raw, out):
    for acc in DEV + HIDDEN:
        seq = read_fasta(os.path.join(raw, acc + ".fna"))
        genes, n_all = read_cds(os.path.join(raw, acc + ".gff3"))
        good = []
        for s, e, strand in sorted(set(genes)):
            if e <= s or (e - s + 1) % 3:
                continue
            frag = seq[s - 1:e]
            if strand == "-":
                frag = revcomp(frag)
            if frag[-3:] in STOPS:
                good.append((s, e, strand))
        sub = "dev" if acc in DEV else "hidden"
        os.makedirs(os.path.join(out, sub), exist_ok=True)
        with open(os.path.join(out, sub, acc + ".fna"), "w") as f:
            f.write(f">{acc}\n")
            for i in range(0, len(seq), 80):
                f.write(seq[i:i + 80] + "\n")
        with open(os.path.join(out, sub, acc + ".tsv"), "w") as f:
            for s, e, strand in good:
                f.write(f"{s}\t{e}\t{strand}\n")
        gc = (seq.count("G") + seq.count("C")) / len(seq) * 100
        print(f"{acc}: {len(seq)} bp, GC {gc:.1f}%, {len(good)} CDS "
              f"(of {n_all} CDS features), "
              f"{100.0 * len(good) / max(1, len(set(genes))):.1f}% of single-interval non-pseudo kept")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
