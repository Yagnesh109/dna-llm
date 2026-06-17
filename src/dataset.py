import torch
import random

# load data
with open("../data/cleaned_dna.txt", "r") as f:
    text = f.read().strip()

chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

# split
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

block_size = 32


def get_batch(split="train", batch_size=32):
    source = train_data if split == "train" else val_data

    x = []
    y = []

    for _ in range(batch_size):
        i = random.randint(0, len(source) - block_size - 1)
        x.append(source[i:i+block_size])
        y.append(source[i+1:i+block_size+1])

    return torch.stack(x), torch.stack(y)