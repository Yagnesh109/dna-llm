# src/model.py

import torch
import torch.nn as nn

class DNA_LSTM(nn.Module):
    def __init__(self, vocab_size, embed_size=16, hidden_size=64):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        x = self.embedding(x)   # (B, T) → (B, T, E)
        out, _ = self.lstm(x)   # (B, T, H)
        out = self.fc(out)      # (B, T, V)
        return out