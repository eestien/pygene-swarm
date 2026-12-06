"""Lane `orfs`. find_candidates(s) -> list of (stop, starts): stop = index of the stop codon's first base;
starts = in-frame start codon indexes after the previous stop, most upstream first."""
STARTS = ("ATG", "GTG", "TTG")
STOPS = ("TAA", "TAG", "TGA")


def find_candidates(s):
    out = []
    for frame in range(3):
        starts = []
        for i in range(frame, len(s) - 2, 3):
            codon = s[i:i + 3]
            if codon in STOPS:
                if starts:
                    out.append((i, starts))
                starts = []
            elif codon in STARTS:
                starts.append(i)
    return out
