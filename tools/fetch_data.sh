#!/usr/bin/env bash
# Download the 4 genomes (FASTA + GFF3) from NCBI and build data/dev + data/hidden.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw data/dev data/hidden
for acc in NC_000907.1 NC_000913.3 NC_007795.1 NC_002516.2; do
  [ -s data/raw/$acc.fna ] || curl -sSf -o data/raw/$acc.fna \
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=$acc&rettype=fasta&retmode=text"
  sleep 1
  [ -s data/raw/$acc.gff3 ] || curl -sSf -o data/raw/$acc.gff3 \
    "https://www.ncbi.nlm.nih.gov/sviewer/viewer.cgi?db=nuccore&report=gff3&id=$acc"
  sleep 1
done
python3 -I tools/prepare_data.py data/raw data
