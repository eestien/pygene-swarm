"""Pipeline (lane `robustness`). predict(dna) -> [(start, end, strand), ...], 1-based inclusive, start < end.
Each step works on one strand: s is the forward sequence or its reverse complement, 0-based positions."""
COMP = str.maketrans("ACGT", "TGCA")
from .orfs import find_candidates
from .starts import choose_start
from .coding import train_stats, coding_score
from .overlaps import filter_overlaps


def predict(dna):
    fwd = "".join(dna.split()).upper()
    rev = fwd.translate(COMP)[::-1]
    n = len(fwd)
    seqs = {"+": fwd, "-": rev}
    cands = [(strand, stop, starts) for strand, s in seqs.items() for stop, starts in find_candidates(s)]
    stats = train_stats(seqs, cands)
    genes = []
    for strand, stop, starts in cands:
        s = seqs[strand]
        start = choose_start(s, stop, starts, stats)
        score = coding_score(s, start, stop, stats)
        if score > 0:
            a, b = start + 1, stop + 3
            if strand == "-":
                a, b = n - b + 1, n - a + 1
            genes.append((a, b, strand, score))
    return [(a, b, strand) for a, b, strand, _ in filter_overlaps(genes)]
