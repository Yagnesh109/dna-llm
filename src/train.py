import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import random

from dataset import data, itos as base_itos  # base-level tokens
from model_transformer import DNA_Transformer

# -----------------------
# Device setup
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------
# K-MER TOKENIZATION
# -----------------------
k = 3  # k-mer size

# Build list of k-mer strings from base token ids
kmer_strings = []
for i in range(len(data) - k + 1):
    window = data[i : i + k].tolist()
    kmer_strings.append("".join(base_itos[idx] for idx in window))

kmers = sorted(set(kmer_strings))
stoi = {kmer: idx for idx, kmer in enumerate(kmers)}
itos = {idx: kmer for kmer, idx in stoi.items()}

# Convert full sequence to k-mer ids
kmer_ids = torch.tensor([stoi[kmer] for kmer in kmer_strings], dtype=torch.long)

# split
n = int(0.9 * len(kmer_ids))
train_data = kmer_ids[:n]
val_data = kmer_ids[n:]

block_size = 32

vocab_size = len(stoi)
print(f"Vocabulary size (k={k}): {vocab_size}")

# k-mer batcher (replaces base-level get_batch)
def get_batch(split="train", batch_size=32):
    source = train_data if split == "train" else val_data

    x = []
    y = []

    for _ in range(batch_size):
        i = random.randint(0, len(source) - block_size - 1)
        x.append(source[i : i + block_size])
        y.append(source[i + 1 : i + block_size + 1])

    return torch.stack(x), torch.stack(y)

# -----------------------
# Model setup
# -----------------------
model = DNA_Transformer(
    vocab_size=vocab_size,
    d_model=128,
    nhead=4,
    num_layers=4,
    block_size=32,
    dropout=0.15  # slightly higher dropout for diversity
).to(device)

# -----------------------
# Loss + Optimizer
# -----------------------
# Label smoothing for diversity
class LabelSmoothingLoss(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, pred, target):
        log_probs = self.log_softmax(pred)
        nll = -log_probs.gather(dim=-1, index=target.unsqueeze(-1))
        nll = nll.squeeze(-1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = self.confidence * nll + self.smoothing * smooth_loss
        return loss.mean()


criterion = LabelSmoothingLoss(smoothing=0.1)
optimizer = optim.Adam(model.parameters(), lr=3e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)

epochs = 20
steps_per_epoch = 200
CHECKPOINT_PATH = Path(__file__).with_name("dna_transformer_kmer.pt")

# -----------------------
# Validation loss
# -----------------------
def estimate_loss():
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for _ in range(50):
            x, y = get_batch("val", batch_size=32)
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits.view(-1, vocab_size), y.view(-1))
            total_loss += loss.item()
    model.train()
    return total_loss / 50


# -----------------------
# GPT-Style Generation (top-p nucleus sampling + temp + optional top-k)
# -----------------------
def decode_kmers(kmer_list):
    """Reconstruct DNA string from overlapping k-mers."""
    if not kmer_list:
        return ""
    dna = kmer_list[0]
    for kmer in kmer_list[1:]:
        dna += kmer[-1]
    return dna


def generate(
    model,
    start_seq,
    length=100,
    temperature=1.2,
    top_p=0.9,
    top_k=None,
    repetition_penalty=1.05,
):
    model.eval()
    # tokenize start_seq into k-mers
    seq = [start_seq[i : i + k] for i in range(len(start_seq) - k + 1)]
    context = torch.tensor([stoi[s] for s in seq], device=device).unsqueeze(0)

    generated = seq.copy()
    for _ in range(length):
        # keep only recent tokens to respect block_size and mask size
        context_window = context[:, -block_size:]
        logits = model(context_window)
        logits = logits[:, -1, :]
        logits = torch.clamp(logits, -10, 10)
        logits = logits / max(temperature, 1e-5)

        if top_k is not None and top_k > 0:
            topk_vals, topk_idx = torch.topk(logits, k=min(top_k, logits.size(-1)))
            probs = torch.softmax(topk_vals, dim=-1)
            next_token_rel = torch.multinomial(probs, num_samples=1)
            next_token = topk_idx.gather(-1, next_token_rel)
        else:
            # Top-p (nucleus) sampling
            probs = torch.softmax(logits, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = sorted_probs.cumsum(dim=-1)

            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False  # keep at least one

            filtered_probs = sorted_probs.masked_fill(sorted_indices_to_remove, 0.0)
            norm = filtered_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            filtered_probs = filtered_probs / norm

            # light repetition penalty against the last token
            last_token = context[:, -1:]
            repeat_mask = sorted_indices == last_token
            penalized = filtered_probs / repetition_penalty
            filtered_probs = torch.where(repeat_mask, penalized, filtered_probs)
            filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            next_token_idx = torch.multinomial(filtered_probs, num_samples=1)
            next_token = sorted_indices.gather(-1, next_token_idx)

        context = torch.cat([context, next_token], dim=1)
        generated.append(itos[next_token.item()])

    return decode_kmers(generated)


# -----------------------
# TRAINING LOOP
# -----------------------
for epoch in range(epochs):
    total_loss = 0
    for step in range(steps_per_epoch):
        x, y = get_batch("train", batch_size=32)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits.view(-1, vocab_size), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    scheduler.step()
    val_loss = estimate_loss()
    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {total_loss/steps_per_epoch:.4f} | Val Loss: {val_loss:.4f}")

# -----------------------
# FINAL GENERATION
# -----------------------
print("\n🔥 SAMPLE GENERATION:")
print(generate(model, start_seq="ATGCG", length=120, temperature=1.2, top_p=0.9))

# -----------------------
# SAVE MODEL
# -----------------------
final_val_loss = estimate_loss()
torch.save({
    "model_state": model.state_dict(),
    "loss": final_val_loss,
    "vocab_size": vocab_size,
    "config": {"d_model":128, "n_layers":4, "block_size":32, "dropout":0.15, "k":k}
}, CHECKPOINT_PATH)

print(f"\n✅ Checkpoint saved: {CHECKPOINT_PATH.name}")
print(f"Final Val Loss: {final_val_loss:.4f}")
