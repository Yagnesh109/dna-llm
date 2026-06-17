"""
DNA dataset generator for sequence-to-sequence models.

Requirements:
- Python standard library
- BioPython (SeqIO) for FASTA parsing
"""

import csv
import random
from pathlib import Path
from typing import Iterable, List, Tuple

from Bio import SeqIO

# ---------------------------------------------------------------------------
# Configuration (edit these defaults as needed)
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent
FASTA_PATH = DATA_DIR / "sequence.fasta"
OUTPUT_PATH = DATA_DIR / "dna_dataset.csv"
TRAIN_PATH = DATA_DIR / "dna_train.csv"
VAL_PATH = DATA_DIR / "dna_val.csv"

WINDOW_SIZE = 100        # window length
STEP_SIZE = 5            # stride between windows (denser windows)
MUTATION_RATE = 0.02     # 1%–5% recommended
TARGET_SAMPLES = 30_000  # larger dataset for seq2seq fidelity
SEED = 42                # reproducibility

VALID_BASES = {"A", "C", "G", "T"}


# ---------------------------------------------------------------------------
# Core utilities
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)


def read_fasta(path: Path) -> str:
    """Load a single FASTA record and return an uppercase DNA string."""
    record = SeqIO.read(path, "fasta")
    seq = str(record.seq).upper()
    # Replace ambiguous/invalid bases deterministically with random valid bases
    cleaned = []
    replacements = 0
    for base in seq:
        if base in VALID_BASES:
            cleaned.append(base)
        else:
            cleaned.append(random.choice(tuple(VALID_BASES)))
            replacements += 1
    if replacements:
        print(f"Warning: replaced {replacements} ambiguous bases with random A/C/G/T")
    seq = "".join(cleaned)

    if len(seq) < WINDOW_SIZE:
        raise ValueError(
            f"Sequence length {len(seq)} is shorter than window size {WINDOW_SIZE}."
        )
    return seq


def sliding_windows(sequence: str, window_size: int, step: int) -> Iterable[str]:
    """Yield overlapping windows across the sequence."""
    for start in range(0, len(sequence) - window_size + 1, step):
        yield sequence[start : start + window_size]


def mutate_sequence(seq: str, mutation_rate: float) -> str:
    """Randomly mutate bases; ensure each mutated base changes."""
    bases = ["A", "C", "G", "T"]
    mutated = []
    changed = False

    for base in seq:
        if random.random() < mutation_rate:
            choices = [b for b in bases if b != base]
            mutated_base = random.choice(choices)
            mutated.append(mutated_base)
            changed = True
        else:
            mutated.append(base)

    # Guarantee at least one mutation if none occurred
    if not changed:
        idx = random.randrange(len(mutated))
        original = mutated[idx]
        mutated[idx] = random.choice([b for b in bases if b != original])

    return "".join(mutated)


def generate_samples(
    sequence: str,
    window_size: int,
    step: int,
    mutation_rate: float,
    target_samples: int,
) -> List[Tuple[str, str, str]]:
    """Create (original, mutated, ancestor) tuples."""
    windows = list(sliding_windows(sequence, window_size, step))
    if not windows:
        raise ValueError("No windows generated; check window and step sizes.")

    samples: List[Tuple[str, str, str]] = []
    w_count = len(windows)
    i = 0

    while len(samples) < target_samples:
        window = windows[i % w_count]
        mutated = mutate_sequence(window, mutation_rate)
        samples.append((window, mutated, window))  # ancestor == original window

        if len(samples) % 1000 == 0:
            print(f"Generated {len(samples)} samples...")

        i += 1

    return samples


def save_csv(rows: List[Tuple[str, str, str]], path: Path) -> None:
    """Write dataset to CSV with headers: original, mutated, ancestor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["original", "mutated", "ancestor"])
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    set_seed(SEED)
    print("Loading FASTA:", FASTA_PATH)
    sequence = read_fasta(FASTA_PATH)

    print("Generating samples...")
    dataset = generate_samples(
        sequence=sequence,
        window_size=WINDOW_SIZE,
        step=STEP_SIZE,
        mutation_rate=MUTATION_RATE,
        target_samples=TARGET_SAMPLES,
    )

    print(f"Saving CSV to: {OUTPUT_PATH}")
    save_csv(dataset, OUTPUT_PATH)

    # train/val split (90/10)
    split = int(0.9 * len(dataset))
    train_rows = dataset[:split]
    val_rows = dataset[split:]

    print(f"Train rows: {len(train_rows)}, Val rows: {len(val_rows)}")
    save_csv(train_rows, TRAIN_PATH)
    save_csv(val_rows, VAL_PATH)
    print(f"Wrote train set -> {TRAIN_PATH.name}, val set -> {VAL_PATH.name}")
    print("Done.")


if __name__ == "__main__":
    main()
