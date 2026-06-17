"""
Generate ancestor DNA from mutated DNA using a seq2seq checkpoint.

Usage:
  python src/generate_seq2seq.py --mutated ACTG... --beam_width 5 --max_len 140
"""

import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from model_seq2seq import DNATransformerSeq2Seq

ROOT = Path(__file__).resolve().parent
CKPT_PATH = ROOT / "dna_seq2seq.pt"


def decode_kmers(kmer_list: List[str]) -> str:
    if not kmer_list:
        return ""
    dna = kmer_list[0]
    for kmer in kmer_list[1:]:
        dna += kmer[-1]
    return dna


def sequence_to_kmers(seq: str, k: int, stride: int = 1) -> List[str]:
    if len(seq) < k:
        return []
    return [seq[i : i + k] for i in range(0, len(seq) - k + 1, stride)]


def tokens_to_kmers(token_ids: List[int], idx2tok: Dict[int, str], bos_idx: int, eos_idx: int, pad_idx: int) -> List[str]:
    kmers: List[str] = []
    for token_id in token_ids:
        if token_id in (eos_idx, pad_idx):
            break
        if token_id == bos_idx:
            continue
        tok = idx2tok.get(token_id, "")
        if tok and not tok.startswith("<"):
            kmers.append(tok)
    return kmers


def get_consensus_sequence(candidates: List[str]) -> str:
    if not candidates:
        return ""
    max_len = max(len(seq) for seq in candidates)
    consensus_chars: List[str] = []

    for i in range(max_len):
        column = [seq[i] for seq in candidates if i < len(seq)]
        if not column:
            continue
        consensus_chars.append(Counter(column).most_common(1)[0][0])
    return "".join(consensus_chars)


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
        dropout=cfg.get("dropout", 0.15),
        decoder_input_dropout=cfg.get("decoder_input_dropout", 0.15),
        max_len=cfg.get("max_len", 1024),
        pad_idx=cfg.get("pad_idx", 0),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tok2idx, idx2tok, cfg


@torch.no_grad()
def beam_search_candidates(
    model,
    tok2idx: Dict[str, int],
    idx2tok: Dict[int, str],
    mutated: str,
    k: int,
    max_len: int,
    beam_width: int,
    length_penalty: float,
    device,
):
    bos_idx = tok2idx["<bos>"]
    eos_idx = tok2idx["<eos>"]
    pad_idx = tok2idx["<pad>"]
    unk_idx = tok2idx.get("<unk>", -1)

    src_kmers = sequence_to_kmers(mutated, k, stride=1)
    if not src_kmers:
        raise ValueError(f"Mutated sequence must be at least length {k} for {k}-mer tokenization.")

    src_tokens = [tok2idx.get(kmer, unk_idx) for kmer in src_kmers]
    if any(t < 0 for t in src_tokens):
        raise ValueError("Tokenizer does not contain required k-mer tokens.")

    src = torch.tensor([src_tokens], dtype=torch.long, device=device)

    beams: List[Tuple[List[int], float, bool]] = [([bos_idx], 0.0, False)]

    for _ in range(max_len):
        candidates: List[Tuple[List[int], float, bool]] = []

        for tokens, score, ended in beams:
            if ended:
                candidates.append((tokens, score, True))
                continue

            tgt = torch.tensor([tokens], dtype=torch.long, device=device)
            logits = model(src, tgt)
            log_probs = F.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)
            top_log_probs, top_idx = torch.topk(log_probs, k=beam_width)

            for lp, tidx in zip(top_log_probs.tolist(), top_idx.tolist()):
                next_tokens = tokens + [tidx]
                next_ended = tidx == eos_idx
                candidates.append((next_tokens, score + lp, next_ended))

        def rank_key(item):
            toks, sc, _ = item
            decoded_len = max(1, len(toks) - 1)
            return sc / (decoded_len ** length_penalty)

        candidates.sort(key=rank_key, reverse=True)
        beams = candidates[:beam_width]

        if all(ended for _, _, ended in beams):
            break

    ranked = sorted(
        beams,
        key=lambda item: item[1] / ((max(1, len(item[0]) - 1)) ** length_penalty),
        reverse=True,
    )
    output: List[Tuple[str, float]] = []
    for tokens, score, _ in ranked:
        kmers = tokens_to_kmers(tokens, idx2tok, bos_idx, eos_idx, pad_idx)
        output.append((decode_kmers(kmers), score))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mutated", type=str, required=True, help="Mutated DNA sequence")
    parser.add_argument("--max_len", type=int, default=140, help="Max number of generated k-mer tokens")
    parser.add_argument("--beam_width", type=int, default=5, help="Beam width")
    parser.add_argument("--length_penalty", type=float, default=0.7, help="Beam search length penalty")
    parser.add_argument("--consensus_topk", type=int, default=5, help="Number of top beams used for consensus voting")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok2idx, idx2tok, cfg = load_model(device)

    k = int(cfg.get("k", 3))

    mutated = args.mutated.upper()
    mutated = "".join(ch for ch in mutated if ch in {"A", "C", "G", "T"})
    if not mutated:
        raise ValueError("Mutated sequence is empty after cleaning.")

    print(f"Device: {device}")
    print(f"Mutated input: {mutated}")

    candidates = beam_search_candidates(
        model=model,
        tok2idx=tok2idx,
        idx2tok=idx2tok,
        mutated=mutated,
        k=k,
        max_len=args.max_len,
        beam_width=args.beam_width,
        length_penalty=args.length_penalty,
        device=device,
    )
    top_k = min(max(1, args.consensus_topk), len(candidates))
    top_candidates = [seq for seq, _ in candidates[:top_k]]
    consensus = get_consensus_sequence(top_candidates)

    print("\nTop beam candidates:")
    for i, (seq, score) in enumerate(candidates[:top_k], 1):
        print(f"{i}. score={score:.4f} | {seq}")

    print("\nConsensus ancestor:\n", consensus)


if __name__ == "__main__":
    main()
