"""
Training script: GPT-style decoder on mutated DNA sequences from CSV.

Prereqs:
- Run data/dataset_creator.py to produce dna_train.csv / dna_val.csv
- Install deps: pip install torch biopython

Runs comfortably on CPU (16GB i7) with small model settings below.
"""

import csv
from pathlib import Path
import random
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model_transformer import DNA_Transformer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TRAIN_CSV = DATA_DIR / "dna_train.csv"
VAL_CSV = DATA_DIR / "dna_val.csv"

EPOCHS = 8
BATCH_SIZE = 64
BLOCK_SIZE = 128  # >= sequence length (100) to cover full window
LR = 3e-4
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VOCAB = ["A", "C", "G", "T"]
stoi = {ch: i for i, ch in enumerate(VOCAB)}
itos = {i: ch for ch, i in stoi.items()}
VOCAB_SIZE = len(VOCAB)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_column(path: Path, column: str) -> List[str]:
    seqs: List[str] = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            seqs.append(row[column].strip().upper())
    return seqs


class DNADataset(Dataset):
    def __init__(self, sequences: List[str]):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        # encode
        x = torch.tensor([stoi[b] for b in seq], dtype=torch.long)
        # next-token prediction: input[:-1] -> target[1:]
        return x[:-1], x[1:]


def collate_batch(batch: List[Tuple[torch.Tensor, torch.Tensor]]):
    xs, ys = zip(*batch)
    x = torch.stack(xs)
    y = torch.stack(ys)
    return x, y


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def main():
    set_seed(SEED)
    print(f"Device: {DEVICE}")

    train_seqs = load_column(TRAIN_CSV, "mutated")
    val_seqs = load_column(VAL_CSV, "mutated")
    print(f"Loaded {len(train_seqs)} train and {len(val_seqs)} val sequences")

    train_ds = DNADataset(train_seqs)
    val_ds = DNADataset(val_seqs)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch
    )

    model = DNA_Transformer(
        vocab_size=VOCAB_SIZE,
        d_model=128,
        nhead=4,
        num_layers=4,
        block_size=BLOCK_SIZE,
        dropout=0.1,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    def run_epoch(loader, train: bool):
        model.train(train)
        total, count = 0.0, 0
        with torch.set_grad_enabled(train):
            for x, y in loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                logits = model(x)
                loss = criterion(logits.view(-1, VOCAB_SIZE), y.view(-1))

                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                total += loss.item()
                count += 1
        return total / max(count, 1)

    best_val = float("inf")
    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(train_loader, train=True)
        val_loss = run_epoch(val_loader, train=False)
        print(f"Epoch {epoch}/{EPOCHS} | train {train_loss:.4f} | val {val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            ckpt = {
                "model_state": model.state_dict(),
                "vocab": VOCAB,
                "config": {"d_model": 128, "nhead": 4, "num_layers": 4, "block_size": BLOCK_SIZE},
                "val_loss": val_loss,
            }
            torch.save(ckpt, DATA_DIR.parent / "src" / "dna_gpt_csv.pt")
            print("Saved checkpoint dna_gpt_csv.pt")


if __name__ == "__main__":
    main()
