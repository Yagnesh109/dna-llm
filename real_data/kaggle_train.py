"""
Consolidated Python Script for training Seq2Seq DNA Reconstruction model on Kaggle.
This file combines the model architecture and training pipeline into a single file.

How to use:
1. Open this file locally, copy its entire contents.
2. Create a new Kaggle Notebook.
3. In Kaggle, select "GPU T4 x2" as the Accelerator.
4. Upload dna_train.csv and dna_val.csv to Kaggle.
5. Paste this code into a Kaggle code cell.
6. Verify file paths in lines 45-46 and run!
"""

import csv
import math
import random
from pathlib import Path
from itertools import product
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# ------------------------------------------------------------
# Kaggle Hardware & Path Configuration
# ------------------------------------------------------------
# Select GPU if available on Kaggle
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {DEVICE}")

# CHANGE THESE PATHS to match where your files are uploaded in Kaggle.
# If you upload files directly to your Kaggle notebook, they will typically 
# be in /kaggle/input/<your-dataset-name>/dna_train.csv.
# Alternatively, if you upload them directly to the working directory:
TRAIN_CSV = Path("dna_train.csv") 
VAL_CSV = Path("dna_val.csv")
CHECKPOINT = Path("dna_seq2seq.pt")

# If files are in a Kaggle Input folder, update these paths, e.g.:
# TRAIN_CSV = Path("/kaggle/input/dna-reconstruction-data/dna_train.csv")
# VAL_CSV = Path("/kaggle/input/dna-reconstruction-data/dna_val.csv")

# ------------------------------------------------------------
# Model Parameters
# ------------------------------------------------------------
EPOCHS = 50
BATCH_SIZE = 64
LR = 3e-4
SEED = 42
KMER_K = 3
KMER_STRIDE = 1
MAX_LEN = 1024

RESUME = False 
USE_REAL_DATA = True

START_MUT_RATE = 0.01
END_MUT_RATE = 0.05
WARMUP_EPOCHS = 2
MIN_LR_SCALE = 0.05
CRITICAL_MOTIFS = ("ATG",)

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
DNA_BASES = ["A", "C", "G", "T"]
ALL_KMERS = ["".join(p) for p in product(DNA_BASES, repeat=KMER_K)]
TOKENS = SPECIAL_TOKENS + ALL_KMERS

PAD_IDX = TOKENS.index("<pad>")
BOS_IDX = TOKENS.index("<bos>")
EOS_IDX = TOKENS.index("<eos>")
UNK_IDX = TOKENS.index("<unk>")
stoi = {tok: i for i, tok in enumerate(TOKENS)}
itos = {i: tok for tok, i in stoi.items()}


# ------------------------------------------------------------
# Model Classes (from model_seq2seq.py)
# ------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


class DNATransformerSeq2Seq(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.15,
        decoder_input_dropout: float = 0.15,
        max_len: int = 1024,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model

        self.src_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        self.dec_in_drop = nn.Dropout(decoder_input_dropout)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.generator = nn.Linear(d_model, vocab_size)

    def _generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        device = src.device
        src_key_padding_mask = src.eq(self.pad_idx)
        tgt_key_padding_mask = tgt_in.eq(self.pad_idx)
        tgt_mask = self._generate_square_subsequent_mask(tgt_in.size(1), device)

        src_emb = self.pos_enc(self.src_embed(src))
        tgt_emb = self.dec_in_drop(self.pos_enc(self.tgt_embed(tgt_in)))

        out = self.transformer(
            src_emb,
            tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.generator(out)


# ------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def mutation_rate(mutated: str, ancestor: str) -> float:
    if not ancestor:
        return 0.0
    mismatches = sum(1 for a, b in zip(mutated, ancestor) if a != b)
    return mismatches / max(len(ancestor), 1)


def mutate_sequence(seq: str, mutation_rate_value: float) -> str:
    seq = seq.upper()
    out: List[str] = []
    changed = False
    for base in seq:
        if base not in DNA_BASES:
            out.append(random.choice(DNA_BASES))
            changed = True
            continue

        if random.random() < mutation_rate_value:
            out.append(random.choice([b for b in DNA_BASES if b != base]))
            changed = True
        else:
            out.append(base)

    if out and not changed:
        idx = random.randrange(len(out))
        original = out[idx]
        out[idx] = random.choice([b for b in DNA_BASES if b != original])

    return "".join(out)


def sequence_to_kmers(seq: str, k: int = KMER_K, stride: int = KMER_STRIDE) -> List[str]:
    seq = seq.upper()
    if len(seq) < k:
        return []
    return [seq[i : i + k] for i in range(0, len(seq) - k + 1, stride)]


def encode_kmers(seq: str, stoi_map: Dict[str, int], k: int = KMER_K) -> List[int]:
    kmers = sequence_to_kmers(seq, k=k, stride=KMER_STRIDE)
    return [stoi_map.get(kmer, UNK_IDX) for kmer in kmers]


def decode_kmers(kmers: Sequence[str]) -> str:
    if not kmers:
        return ""
    seq = kmers[0]
    for kmer in kmers[1:]:
        seq += kmer[-1]
    return seq


def tokens_to_dna(token_ids: Sequence[int], idx2tok: Dict[int, str], eos_idx: int, pad_idx: int) -> str:
    kmers: List[str] = []
    for token_id in token_ids:
        if token_id in (eos_idx, pad_idx):
            break
        tok = idx2tok.get(int(token_id), "")
        if tok and not tok.startswith("<"):
            kmers.append(tok)
    return decode_kmers(kmers)


def greedy_decode_batch(model, src: torch.Tensor, max_steps: int) -> torch.Tensor:
    batch_size = src.size(0)
    decoded = torch.full((batch_size, 1), BOS_IDX, dtype=torch.long, device=src.device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device)

    for _ in range(max_steps):
        logits = model(src, decoded)
        next_token = torch.argmax(logits[:, -1, :], dim=-1)
        next_token = torch.where(
            finished,
            torch.full_like(next_token, EOS_IDX),
            next_token,
        )
        decoded = torch.cat([decoded, next_token.unsqueeze(1)], dim=1)
        finished = finished | next_token.eq(EOS_IDX)
        if finished.all():
            break
    return decoded[:, 1:]


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            insert_cost = curr[j - 1] + 1
            delete_cost = prev[j] + 1
            replace_cost = prev[j - 1] + (0 if ca == cb else 1)
            curr.append(min(insert_cost, delete_cost, replace_cost))
        prev = curr
    return prev[-1]


def gc_content(seq: str) -> float:
    if not seq:
        return 0.0
    gc = sum(1 for c in seq if c in {"G", "C"})
    return gc / len(seq)


def motif_recovery_score(pred: str, target: str, motifs: Sequence[str]) -> float:
    target_present = [m for m in motifs if m in target]
    if not target_present:
        return 1.0
    recovered = sum(1 for m in target_present if m in pred)
    return recovered / len(target_present)


def load_rows(path: Path) -> List[Tuple[str, str, str]]:
    rows: List[Tuple[str, str, str]] = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            original = row.get("original", "").strip().upper()
            mutated = row["mutated"].strip().upper()
            ancestor = row["ancestor"].strip().upper()

            if not original:
                original = ancestor

            rows.append((original, mutated, ancestor))
    return rows


# ------------------------------------------------------------
# Datasets
# ------------------------------------------------------------
class CurriculumDNAPairs(Dataset):
    def __init__(self, rows: Sequence[Tuple[str, str, str]], k: int = KMER_K):
        self.rows = list(rows)
        self.k = k
        self.current_mutation_rate = START_MUT_RATE

    def set_mutation_rate(self, rate: float) -> None:
        self.current_mutation_rate = rate

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        original, _, ancestor = self.rows[idx]
        source_mutated = mutate_sequence(original, self.current_mutation_rate)

        src = encode_kmers(source_mutated, stoi, self.k)
        tgt = encode_kmers(ancestor, stoi, self.k)

        tgt_in = [BOS_IDX] + tgt
        tgt_out = tgt + [EOS_IDX]

        return (
            torch.tensor(src, dtype=torch.long),
            torch.tensor(tgt_in, dtype=torch.long),
            torch.tensor(tgt_out, dtype=torch.long),
        )


class StaticDNAPairs(Dataset):
    def __init__(self, rows: Sequence[Tuple[str, str, str]], k: int = KMER_K):
        self.rows = list(rows)
        self.k = k

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        _, mutated, ancestor = self.rows[idx]
        src = encode_kmers(mutated, stoi, self.k)
        tgt = encode_kmers(ancestor, stoi, self.k)

        tgt_in = [BOS_IDX] + tgt
        tgt_out = tgt + [EOS_IDX]

        return (
            torch.tensor(src, dtype=torch.long),
            torch.tensor(tgt_in, dtype=torch.long),
            torch.tensor(tgt_out, dtype=torch.long),
        )


def collate(batch):
    srcs, tgts_in, tgts_out = zip(*batch)
    max_s = min(max(len(x) for x in srcs), MAX_LEN)
    max_t = min(max(len(x) for x in tgts_in), MAX_LEN)

    def pad(seq: torch.Tensor, max_len: int):
        if len(seq) > max_len:
            seq = seq[:max_len]
        out = torch.full((max_len,), PAD_IDX, dtype=torch.long)
        out[: len(seq)] = seq
        return out

    src_pad = torch.stack([pad(s, max_s) for s in srcs])
    tgt_in_pad = torch.stack([pad(t, max_t) for t in tgts_in])
    tgt_out_pad = torch.stack([pad(t, max_t) for t in tgts_out])
    return src_pad, tgt_in_pad, tgt_out_pad


def build_scheduler(optimizer, steps_per_epoch: int):
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = max(1, WARMUP_EPOCHS * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)

        cosine_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, (step - warmup_steps) / cosine_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return MIN_LR_SCALE + (1.0 - MIN_LR_SCALE) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def evaluate_model(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    batch_count = 0
    lev_sum = 0.0
    gc_delta_sum = 0.0
    motif_sum = 0.0
    exact_match_count = 0
    char_matches = 0
    char_total = 0
    sample_count = 0

    with torch.no_grad():
        for src, tgt_in, tgt_out in loader:
            src = src.to(DEVICE)
            tgt_in = tgt_in.to(DEVICE)
            tgt_out = tgt_out.to(DEVICE)

            logits = model(src, tgt_in)
            loss = criterion(logits.view(-1, len(TOKENS)), tgt_out.view(-1))
            total_loss += loss.item()
            batch_count += 1

            pred_tokens = greedy_decode_batch(model, src, max_steps=min(MAX_LEN, tgt_out.size(1)))
            pred_tokens_cpu = pred_tokens.cpu().tolist()
            target_tokens_cpu = tgt_out.cpu().tolist()

            for pred_ids, target_ids in zip(pred_tokens_cpu, target_tokens_cpu):
                pred_seq = tokens_to_dna(pred_ids, itos, EOS_IDX, PAD_IDX)
                target_seq = tokens_to_dna(target_ids, itos, EOS_IDX, PAD_IDX)

                lev_sum += levenshtein_distance(pred_seq, target_seq)
                gc_delta_sum += abs(gc_content(pred_seq) - gc_content(target_seq))
                motif_sum += motif_recovery_score(pred_seq, target_seq, CRITICAL_MOTIFS)
                exact_match_count += int(pred_seq == target_seq)

                common_len = min(len(pred_seq), len(target_seq))
                char_matches += sum(
                    1 for i in range(common_len) if pred_seq[i] == target_seq[i]
                )
                char_total += max(len(target_seq), 1)
                sample_count += 1

    return {
        "loss": total_loss / max(batch_count, 1),
        "levenshtein": lev_sum / max(sample_count, 1),
        "gc_delta": gc_delta_sum / max(sample_count, 1),
        "motif_recovery": motif_sum / max(sample_count, 1),
        "exact_match": exact_match_count / max(sample_count, 1),
        "char_acc": char_matches / max(char_total, 1),
    }


def epoch_mutation_rate(epoch_idx_1_based: int) -> float:
    if EPOCHS <= 1:
        return END_MUT_RATE
    progress = (epoch_idx_1_based - 1) / (EPOCHS - 1)
    return START_MUT_RATE + (END_MUT_RATE - START_MUT_RATE) * progress


# ------------------------------------------------------------
# Main Training Loop
# ------------------------------------------------------------
def main():
    set_seed(SEED)
    print(f"Device configured: {DEVICE}")

    # Check that datasets exist
    if not TRAIN_CSV.exists() or not VAL_CSV.exists():
        print(f"Error: Could not find training files. Please check paths:")
        print(f"  TRAIN_CSV: {TRAIN_CSV.resolve()}")
        print(f"  VAL_CSV: {VAL_CSV.resolve()}")
        return

    train_rows = load_rows(TRAIN_CSV)
    val_rows = load_rows(VAL_CSV)

    train_rates = [mutation_rate(r[1], r[2]) for r in train_rows]
    val_rates = [mutation_rate(r[1], r[2]) for r in val_rows]
    print(
        f"Loaded {len(train_rows)} train rows, {len(val_rows)} val rows | "
        f"observed train mutation mean={sum(train_rates)/max(len(train_rates),1):.4f}, "
        f"val mutation mean={sum(val_rates)/max(len(val_rates),1):.4f}"
    )

    if USE_REAL_DATA:
        print("Training on REAL dataset (no curriculum mutation scaling).")
        train_ds = StaticDNAPairs(train_rows, k=KMER_K)
    else:
        print("Training on SYNTHETIC dataset with curriculum mutation scaling.")
        train_ds = CurriculumDNAPairs(train_rows, k=KMER_K)
        
    val_ds = StaticDNAPairs(val_rows, k=KMER_K)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate,
    )

    model = DNATransformerSeq2Seq(
        vocab_size=len(TOKENS),
        d_model=256,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=1024,
        dropout=0.15,
        decoder_input_dropout=0.15,
        max_len=MAX_LEN,
        pad_idx=PAD_IDX,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.01)
    scheduler = build_scheduler(optimizer, steps_per_epoch=max(len(train_loader), 1))

    best_val = float("inf")
    start_epoch = 1
    global_step = 0

    # RESUME LOGIC
    if RESUME and CHECKPOINT.exists():
        ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt.get("optimizer_state", optimizer.state_dict()))
        scheduler.load_state_dict(ckpt.get("scheduler_state", scheduler.state_dict()))
        best_val = ckpt.get("val_loss", float("inf"))
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("global_step", 0)
        print(f"Resumed from {CHECKPOINT.name} at epoch {start_epoch}")

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()

        if not USE_REAL_DATA:
            curr_rate = epoch_mutation_rate(epoch)
            train_ds.set_mutation_rate(curr_rate)
        else:
            curr_rate = sum(train_rates) / max(len(train_rates), 1)

        total = 0.0
        count = 0

        for src, tgt_in, tgt_out in train_loader:
            src = src.to(DEVICE)
            tgt_in = tgt_in.to(DEVICE)
            tgt_out = tgt_out.to(DEVICE)

            logits = model(src, tgt_in)
            loss = criterion(logits.view(-1, len(TOKENS)), tgt_out.view(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            total += loss.item()
            count += 1

        train_loss = total / max(count, 1)
        val_metrics = evaluate_model(model, val_loader, criterion)
        val_loss = val_metrics["loss"]
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch}/{EPOCHS} | mutation_rate={curr_rate:.4f} | "
            f"lr={current_lr:.7f} | train {train_loss:.4f} | val {val_loss:.4f} | "
            f"exact_match={val_metrics['exact_match']:.4f} | char_acc={val_metrics['char_acc']:.4f} | "
            f"lev={val_metrics['levenshtein']:.2f} | gc_delta={val_metrics['gc_delta']:.4f} | "
            f"motif_recovery={val_metrics['motif_recovery']:.4f}"
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "tok2idx": stoi,
                    "idx2tok": itos,
                    "config": {
                        "d_model": model.d_model,
                        "nhead": 8,
                        "num_encoder_layers": 6,
                        "num_decoder_layers": 6,
                        "dim_feedforward": 1024,
                        "dropout": 0.15,
                        "decoder_input_dropout": 0.15,
                        "max_len": MAX_LEN,
                        "pad_idx": PAD_IDX,
                        "k": KMER_K,
                        "kmer_stride": KMER_STRIDE,
                        "special_tokens": SPECIAL_TOKENS,
                    },
                    "val_loss": val_loss,
                    "val_metrics": val_metrics,
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "epoch": epoch,
                    "global_step": global_step,
                },
                CHECKPOINT,
            )
            print(f"Saved checkpoint -> {CHECKPOINT.name}")


if __name__ == "__main__":
    main()
