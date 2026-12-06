"""Lane `coding`. train_stats(seqs, cands) -> stats; coding_score(s, start, stop, stats) -> float.
predict.py keeps a candidate when coding_score > 0."""
MIN_LEN = 300                 # the textbook "100 codons" rule


def train_stats(seqs, cands):
    return None


def coding_score(s, start, stop, stats):
    return (stop + 3 - start) - MIN_LEN + 1   # > 0 when the ORF is at least 100 codons
