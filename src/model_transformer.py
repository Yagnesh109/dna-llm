import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# -------------------------
# Positional Encoding
# -------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)

        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.pe = pe.unsqueeze(0)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)].to(x.device)
        return x


# -------------------------
# Transformer Model
# -------------------------
class DNA_Transformer(nn.Module):
    def __init__(
        self,
        vocab_size=4,
        d_model=64,
        nhead=4,
        num_layers=2,
        block_size=32,
        dropout=0.1,
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=dropout,
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.fc = nn.Linear(d_model, vocab_size)

        self.block_size = block_size

    def forward(self, x):
        # causal mask: prevent attention to future positions
        seq_len = x.size(1)
        device = x.device
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()

        x = self.embedding(x)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        # attn_mask applies to each encoder layer (batch_first compatible)
        x = self.transformer(x, mask)
        logits = self.fc(x)
        return logits
