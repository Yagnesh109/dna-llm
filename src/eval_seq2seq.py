import csv
import argparse
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader

from model_seq2seq import DNATransformerSeq2Seq

ROOT = Path(__file__).resolve().parent
CKPT_PATH = ROOT / "dna_seq2seq.pt"
VAL_CSV = ROOT.parent / "data" / "dna_val.csv"

def decode_kmers(kmer_list: List[str]) -> str:
    """Reconstruct DNA string from overlapping k-mers."""
    if not kmer_list: return ""
    dna = kmer_list[0]
    for kmer in kmer_list[1:]:
        dna += kmer[-1]
    return dna

def sequence_to_kmers(seq: str, k: int) -> List[str]:
    """Split DNA into overlapping k-mers."""
    if len(seq) < k: return []
    return [seq[i : i + k] for i in range(len(seq) - k + 1)]

def load_model(device):
    ckpt = torch.load(CKPT_PATH, map_location=device)
    cfg = ckpt["config"]
    tok2idx = ckpt["tok2idx"]
    idx2tok = {int(k): v for k, v in ckpt["idx2tok"].items()}

    model = DNATransformerSeq2Seq(
        vocab_size=len(tok2idx),
        d_model=cfg.get("d_model", 256),
        nhead=cfg.get("nhead", 8),
        num_encoder_layers=cfg.get("num_encoder_layers", 6),
        num_decoder_layers=cfg.get("num_decoder_layers", 6),
        dim_feedforward=cfg.get("dim_feedforward", 1024),
        dropout=cfg.get("dropout", 0.1),
        max_len=cfg.get("max_len", 256),
        pad_idx=cfg.get("pad_idx", 0),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tok2idx, idx2tok, cfg

def levenshtein(a: str, b: str) -> int:
    n, m = len(a), len(b)
    if n < m: a, b = b, a; n, m = m, n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]

class ValDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], tok2idx, k: int):
        self.pairs = pairs
        self.tok2idx = tok2idx
        self.k = k
        self.bos_idx = tok2idx["<bos>"]
        self.eos_idx = tok2idx["<eos>"]
        self.unk_idx = tok2idx.get("<unk>", 0)

    def encode(self, seq: str):
        kmers = sequence_to_kmers(seq, self.k)
        return [self.tok2idx.get(km, self.unk_idx) for km in kmers]

    def __len__(self): return len(self.pairs)

    def __getitem__(self, idx):
        mutated, ancestor = self.pairs[idx]
        src = self.encode(mutated)
        tgt = self.encode(ancestor)
        return torch.tensor(src), torch.tensor([self.bos_idx] + tgt), torch.tensor(tgt + [self.eos_idx])

def collate(batch, pad_idx):
    srcs, tgt_ins, tgt_outs = zip(*batch)
    max_s, max_t = max(len(s) for s in srcs), max(len(t) for t in tgt_ins)
    def pad(seq, ml):
        out = torch.full((ml,), pad_idx, dtype=torch.long)
        out[:len(seq)] = seq[:ml]
        return out
    return torch.stack([pad(s, max_s) for s in srcs]), torch.stack([pad(t, max_t) for t in tgt_ins]), torch.stack([pad(t, max_t) for t in tgt_outs])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok2idx, idx2tok, cfg = load_model(device)
    k = cfg.get("k", 3)
    
    rows = []
    with VAL_CSV.open() as f:
        reader = csv.DictReader(f)
        for row in reader: rows.append((row["mutated"].strip().upper(), row["ancestor"].strip().upper()))
    if args.limit: rows = rows[:args.limit]

    loader = DataLoader(ValDataset(rows, tok2idx, k), batch_size=args.batch_size, collate_fn=lambda b: collate(b, tok2idx["<pad>"]))

    exact, correct_chars, total_chars, lev_total, processed = 0, 0, 0, 0, 0
    for src, tgt_in, tgt_out in loader:
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
        with torch.no_grad():
            pred = model(src, tgt_in).argmax(dim=-1)

        for b in range(src.size(0)):
            p_ids = [idx for idx in pred[b, 1:].tolist() if idx not in (tok2idx["<pad>"], tok2idx["<eos>"])]
            t_ids = [idx for idx in tgt_out[b, :-1].tolist() if idx not in (tok2idx["<pad>"], tok2idx["<eos>"])]
            
            p_str = decode_kmers([idx2tok[i] for i in p_ids if not idx2tok[i].startswith("<")])
            t_str = decode_kmers([idx2tok[i] for i in t_ids if not idx2tok[i].startswith("<")])

            if p_str == t_str: exact += 1
            lev_total += levenshtein(p_str, t_str)
            
            for i in range(max(len(p_str), len(t_str))):
                total_chars += 1
                if i < len(p_str) and i < len(t_str) and p_str[i] == t_str[i]: correct_chars += 1
            processed += 1

    print(f"Exact match: {exact}/{processed} ({exact/processed:.2%})")
    print(f"Char accuracy: {correct_chars/total_chars:.2%}")
    print(f"Mean Levenshtein: {lev_total/processed:.2f}")

if __name__ == "__main__": main()