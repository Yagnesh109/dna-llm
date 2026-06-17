"""
Quick QC for DNA sequences: GC%, length, and k-mer (k=3) frequency.

Usage examples:
  python src/qc_sequences.py --seq ACTG...
  python src/qc_sequences.py --file generated.txt        # one sequence per line
  python src/qc_sequences.py --file data/dna_dataset.csv --column mutated --limit 5
"""

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Iterable, List

VALID = set("ACGT")


def load_sequences(args) -> List[str]:
    if args.seq:
        return [args.seq.strip().upper()]

    if not args.file:
        raise ValueError("Provide --seq or --file")

    path = Path(args.file)
    if not path.exists():
        raise FileNotFoundError(path)

    sequences: List[str] = []
    if path.suffix.lower() == ".csv" and args.column:
        with path.open() as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                sequences.append(row[args.column].strip().upper())
                if args.limit and len(sequences) >= args.limit:
                    break
    else:
        with path.open() as f:
            for i, line in enumerate(f):
                seq = line.strip().upper()
                if seq:
                    sequences.append(seq)
                if args.limit and len(sequences) >= args.limit:
                    break
    if not sequences:
        raise ValueError("No sequences loaded")
    return sequences


def gc_content(seq: str) -> float:
    seq = "".join(ch for ch in seq if ch in VALID)
    if not seq:
        return 0.0
    gc = seq.count("G") + seq.count("C")
    return 100.0 * gc / len(seq)


def kmer_counts(seq: str, k: int = 3) -> Counter:
    seq = "".join(ch for ch in seq if ch in VALID)
    counts = Counter()
    for i in range(len(seq) - k + 1):
        kmer = seq[i : i + k]
        if len(kmer) == k:
            counts[kmer] += 1
    return counts


def summarize(seqs: Iterable[str], k: int = 3):
    results = []
    for seq in seqs:
        length = len(seq)
        gc = gc_content(seq)
        counts = kmer_counts(seq, k)
        top = counts.most_common(5)
        results.append(
            {
                "length": length,
                "gc%": gc,
                "top_kmers": top,
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", type=str, help="Single sequence string")
    parser.add_argument("--file", type=str, help="Path to file (txt or csv)")
    parser.add_argument("--column", type=str, help="CSV column name to read")
    parser.add_argument("--limit", type=int, default=None, help="Limit sequences read")
    parser.add_argument("--k", type=int, default=3, help="k-mer size")
    args = parser.parse_args()

    seqs = load_sequences(args)
    summaries = summarize(seqs, k=args.k)

    for i, s in enumerate(summaries, 1):
        print(f"Seq {i}: length={s['length']}, GC%={s['gc%']:.2f}")
        print("  top k-mers:")
        for kmer, count in s["top_kmers"]:
            print(f"    {kmer}: {count}")


if __name__ == "__main__":
    main()
