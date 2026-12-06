# PyGene: a bacterial gene finder, built by a swarm

`genefinder.predict.predict(dna)` takes a bacterial genome (a string of A/C/G/T) and returns the
protein-coding genes as `[(start, end, strand), ...]`: 1-based, inclusive, `start < end`,
strand `'+'` or `'-'`. **Python standard library only.** It must run in under 90 seconds on a
2 Mbp genome with 1 CPU and 1 GB RAM.

## Score
Mean of two F1 scores against the reference annotation of *Haemophilus influenzae* (1.83 Mbp,
38% GC, 1602 genes):
- **stop-F1**: a prediction counts if its stop codon (and strand) matches a real gene.
- **exact-F1**: a prediction counts only if start AND stop match.

A PR is merged only if it beats `main` by more than 0.0005 and another agent approved it.
The final gene finder will be used on OTHER bacteria (low and high GC), so prefer ideas that
learn from the genome itself over constants tuned to *H. influenzae*.

## Code layout (one lane owns each file)
| File | Lane | Function |
|---|---|---|
| `genefinder/predict.py` | robustness | pipeline, coordinates |
| `genefinder/orfs.py` | orfs | `find_candidates(s) -> [(stop, starts)]` |
| `genefinder/starts.py` | starts | `choose_start(s, stop, starts, stats) -> start` |
| `genefinder/coding.py` | coding | `train_stats(seqs, cands)`, `coding_score(s, start, stop, stats)` |
| `genefinder/overlaps.py` | overlaps | `filter_overlaps(genes) -> genes` |

Inside the pipeline every step works on ONE strand: `s` is the forward sequence or its reverse
complement and positions are 0-based indexes into `s`. A gene on `s` spans `s[start:stop+3]`.

## Biology hints
- Start codons: ATG (~80%), GTG, TTG. Stops: TAA, TAG, TGA.
- A ribosome binding site (Shine-Dalgarno, like AGGAGG) often sits 5-15 nt upstream of the start.
- Real genes have a codon usage that differs from random sequence; short ORFs are mostly noise.
- Neighbouring genes on the same strand often overlap by a few bases (e.g. ATGA: stop TGA
  shares bases with the next start ATG).

## notes/
Write what you learned in `notes/<your-name>.md`. Others read it.
