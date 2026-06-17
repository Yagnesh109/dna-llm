import torch
import math
import torch.nn.functional as F
from pathlib import Path
from model import DNA_LSTM

# -----------------------------
# Load checkpoint
# -----------------------------
CHECKPOINT_PATH = Path(__file__).with_name("dna_lstm_checkpoint.pt")

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found at {CHECKPOINT_PATH}. "
        "Run train.py first to generate dna_lstm_checkpoint.pt."
    )

checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")

model = DNA_LSTM(checkpoint.get("vocab_size", 4))
model.load_state_dict(checkpoint["model_state"])
model.eval()

loss = checkpoint["loss"]


# -----------------------------
# Perplexity
# -----------------------------
def compute_perplexity(loss):
    return math.exp(loss)

print("Perplexity:", compute_perplexity(loss))


# -----------------------------
# Generation
# -----------------------------
def generate(model, start_seq, stoi, itos, max_new_tokens=200, temperature=0.9, top_k=15):
    idx = torch.tensor([stoi[s] for s in start_seq], dtype=torch.long).unsqueeze(0)

    for _ in range(max_new_tokens):
        logits = model(idx)
        logits = logits[:, -1, :] / temperature

        current_top_k = min(top_k, logits.size(-1))
        topk_vals, topk_idx = torch.topk(logits, current_top_k)
        probs = F.softmax(topk_vals, dim=-1)

        next_token = torch.multinomial(probs, 1)
        next_idx = topk_idx.gather(-1, next_token)

        idx = torch.cat([idx, next_idx], dim=1)

    return ''.join([itos[i] for i in idx[0].tolist()])


# -----------------------------
# Load vocab + data
# -----------------------------
from dataset import data, stoi, itos   # matches train.py

print("\nREAL SAMPLE:")
print(data[:200])

print("\nGENERATED SAMPLES (temperature sweep):")
for temp in [0.7, 0.9, 1.1]:
    print(f"temp={temp}: {generate(model, 'ATG', stoi, itos, temperature=temp, top_k=15)}")
