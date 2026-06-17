"""
Pure Python script to align real Nanopore reads from reads.fastq.gz
to Ecoli_K12_MG1655.fasta and extract paired mutated->ancestor sequence windows.

No external alignment tools (minimap2, samtools, pysam) required.
"""

import gzip
import csv
from pathlib import Path
from collections import defaultdict, Counter

# Paths
REAL_DATA_DIR = Path(__file__).resolve().parent
FASTA_PATH = REAL_DATA_DIR / "Ecoli_K12_MG1655.fasta"
FASTQ_PATH = REAL_DATA_DIR / "reads.fastq.gz"
OUTPUT_CSV = REAL_DATA_DIR.parent / "data" / "real_dna_dataset.csv"

# Configuration
KMER_SIZE = 15
WINDOW_SIZE = 100
MAX_KMER_OCCURRENCES = 5  # Ignore extremely common k-mers for speed and accuracy
MIN_SEED_VOTES = 3        # Minimum number of matching seeds to trust an alignment


def load_reference(fasta_path: Path) -> str:
    print(f"Loading reference genome from {fasta_path.name}...")
    seq_lines = []
    with fasta_path.open("r") as f:
        for line in f:
            if line.startswith(">"):
                continue
            seq_lines.append(line.strip().upper())
    ref_seq = "".join(seq_lines)
    print(f"Loaded reference genome. Length: {len(ref_seq):,} bp")
    return ref_seq


def build_kmer_index(ref_seq: str, k: int):
    print(f"Building {k}-mer reference index (this takes ~10 seconds)...")
    temp_index = defaultdict(list)
    for i in range(len(ref_seq) - k + 1):
        kmer = ref_seq[i : i + k]
        # Skip ambiguous bases
        if "N" in kmer:
            continue
        temp_index[kmer].append(i)
    
    # Filter out highly repetitive kmers to speed up lookup
    index = {}
    for kmer, positions in temp_index.items():
        if len(positions) <= MAX_KMER_OCCURRENCES:
            index[kmer] = positions
            
    print(f"Index built with {len(index):,} unique/low-frequency {k}-mers.")
    return index


def parse_fastq_gz(fastq_path: Path):
    print(f"Reading reads from {fastq_path.name}...")
    reads = []
    with gzip.open(fastq_path, "rt") as f:
        while True:
            header = f.readline()
            if not header:
                break
            seq = f.readline().strip().upper()
            plus = f.readline()
            qual = f.readline().strip()
            
            # Keep only reads with valid characters
            if all(base in "ACGT" for base in seq):
                reads.append(seq)
    print(f"Loaded {len(reads)} valid reads.")
    return reads


def align_read(read_seq: str, index: dict, k: int) -> int:
    """Find the best reference coordinate for the read using seed voting."""
    votes = Counter()
    # Sample non-overlapping k-mers from the read
    for i in range(0, len(read_seq) - k + 1, k):
        kmer = read_seq[i : i + k]
        if kmer in index:
            for ref_pos in index[kmer]:
                # Vote for the starting position of the read in the reference
                inferred_start = ref_pos - i
                votes[inferred_start] += 1
                
    if not votes:
        return -1
        
    best_pos, vote_count = votes.most_common(1)[0]
    if vote_count >= MIN_SEED_VOTES:
        return best_pos
    return -1


def main():
    if not FASTA_PATH.exists():
        print(f"Error: Reference FASTA not found at {FASTA_PATH}")
        return
    if not FASTQ_PATH.exists():
        print(f"Error: FASTQ reads not found at {FASTQ_PATH}")
        return

    ref_seq = load_reference(FASTA_PATH)
    index = build_kmer_index(ref_seq, KMER_SIZE)
    reads = parse_fastq_gz(FASTQ_PATH)

    print("Aligning reads and extracting sequence windows...")
    pairs = []
    aligned_count = 0

    for idx, read_seq in enumerate(reads):
        ref_start = align_read(read_seq, index, KMER_SIZE)
        if ref_start < 0 or ref_start + len(read_seq) > len(ref_seq):
            continue  # Skip unmapped or out-of-bounds reads
            
        aligned_count += 1
        
        # Slide windows across the read and pair with matching reference genome slices
        # Adjusting for indel shifts using local sliding search (step = 5 for dense dataset)
        for i in range(0, len(read_seq) - WINDOW_SIZE + 1, 5):
            mutated_win = read_seq[i : i + WINDOW_SIZE]
            
            # Find the best local alignment offset in the reference to correct for indels
            best_ref_win = ""
            best_matches = 0
            best_offset = 0
            
            # Search in a range of +/- 15 bases
            for offset in range(-15, 16):
                ref_idx = ref_start + i + offset
                if ref_idx < 0 or ref_idx + WINDOW_SIZE > len(ref_seq):
                    continue
                candidate_win = ref_seq[ref_idx : ref_idx + WINDOW_SIZE]
                
                # Count matching characters
                matches = sum(1 for a, b in zip(mutated_win, candidate_win) if a == b)
                if matches > best_matches:
                    best_matches = matches
                    best_ref_win = candidate_win
                    best_offset = offset
            
            # Only keep pairs with at least 72% identity (mutation/error rate <= 28%)
            if best_matches >= 72 and len(mutated_win) == WINDOW_SIZE and len(best_ref_win) == WINDOW_SIZE:
                pairs.append((mutated_win, best_ref_win))

    print(f"Aligned {aligned_count}/{len(reads)} reads.")
    print(f"Extracted {len(pairs):,} high-identity sequence windows of length {WINDOW_SIZE}.")

    # Save to CSV (full dataset)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mutated", "ancestor"])
        writer.writerows(pairs)
    print(f"Saved full dataset successfully to: {OUTPUT_CSV.resolve()}")

    # 90/10 split
    import random
    random.seed(42)
    random.shuffle(pairs)
    split_idx = int(0.9 * len(pairs))
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]

    train_path = OUTPUT_CSV.parent / "dna_train.csv"
    val_path = OUTPUT_CSV.parent / "dna_val.csv"

    # Backup synthetic files if they exist and haven't been backed up yet
    for path in (train_path, val_path):
        if path.exists() and not (path.parent / f"synthetic_{path.name}").exists():
            backup_path = path.parent / f"synthetic_{path.name}"
            path.rename(backup_path)
            print(f"Backed up synthetic dataset to: {backup_path.name}")

    # Write real datasets
    with train_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mutated", "ancestor"])
        writer.writerows(train_pairs)
    print(f"Saved real train set ({len(train_pairs):,} rows) -> {train_path.name}")

    with val_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mutated", "ancestor"])
        writer.writerows(val_pairs)
    print(f"Saved real val set ({len(val_pairs):,} rows) -> {val_path.name}")



if __name__ == "__main__":
    main()
