import csv
import io
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model_seq2seq import DNATransformerSeq2Seq  # noqa: E402

DNA_COLORS = {
    "A": "#00ff66",
    "T": "#ff3b30",
    "C": "#00d2ff",
    "G": "#ffcc00",
}


def inject_dna_theme() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

            :root {
                --dna-a: #00ff66;
                --dna-t: #ff3b30;
                --dna-c: #00d2ff;
                --dna-g: #ffcc00;
                --dna-bg: #070b10;
                --dna-panel: rgba(255, 255, 255, 0.02);
                --dna-border: rgba(255, 255, 255, 0.08);
                --dna-accent: #00d2ff;
            }

            /* Global Font and Background */
            .stApp {
                background: radial-gradient(circle at top right, #0d1e2e 0%, #05080c 60%, #030407 100%);
                color: #e2e8f0 !important;
                font-family: 'Outfit', sans-serif !important;
            }

            [data-testid="stSidebar"] {
                background: #05080c !important;
                border-right: 1px solid var(--dna-border);
            }

            [data-testid="stSidebar"] * {
                color: #e2e8f0 !important;
                font-family: 'Outfit', sans-serif !important;
            }

            /* Headers and Text */
            h1, h2, h3, h4, h5, h6, p, span, label {
                font-family: 'Outfit', sans-serif !important;
            }

            /* Custom DNA sequence box */
            .dna-seq {
                font-family: "Consolas", "Courier New", monospace !important;
                font-size: 1.05rem;
                line-height: 1.8;
                background: #020406 !important;
                border: 1px solid var(--dna-border) !important;
                border-radius: 12px;
                padding: 0.9rem;
                overflow-x: auto;
                white-space: nowrap;
                box-shadow: inset 0 2px 10px rgba(0, 0, 0, 0.9);
            }

            .dna-base {
                font-weight: 700;
                display: inline-block;
                width: 0.8rem;
                text-align: center;
                margin-right: 1px;
            }

            .dna-A { color: var(--dna-a) !important; text-shadow: 0 0 8px rgba(0, 255, 102, 0.5); }
            .dna-T { color: var(--dna-t) !important; text-shadow: 0 0 8px rgba(255, 59, 48, 0.5); }
            .dna-C { color: var(--dna-c) !important; text-shadow: 0 0 8px rgba(0, 210, 255, 0.5); }
            .dna-G { color: var(--dna-g) !important; text-shadow: 0 0 8px rgba(255, 204, 0, 0.5); }

            /* Glassmorphic Panel Cards */
            .dna-card {
                background: var(--dna-panel) !important;
                border: 1px solid var(--dna-border) !important;
                border-left: 6px solid var(--dna-accent) !important;
                border-radius: 16px !important;
                padding: 1.25rem;
                backdrop-filter: blur(12px);
                box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            }

            .dna-legend {
                background: rgba(255, 255, 255, 0.01) !important;
                border: 1px solid var(--dna-border) !important;
                border-radius: 12px;
                padding: 0.75rem 1rem;
                backdrop-filter: blur(8px);
            }

            /* Custom glowing buttons */
            div.stButton > button {
                background: linear-gradient(135deg, #00d2ff 0%, #0066ff 100%) !important;
                color: #ffffff !important;
                border: none !important;
                border-radius: 8px !important;
                font-family: 'Outfit', sans-serif !important;
                font-weight: 600 !important;
                font-size: 1rem !important;
                padding: 0.6rem 2.2rem !important;
                box-shadow: 0 0 15px rgba(0, 210, 255, 0.3) !important;
                transition: all 0.3s ease !important;
            }

            div.stButton > button:hover {
                transform: translateY(-2px) !important;
                box-shadow: 0 0 25px rgba(0, 210, 255, 0.6) !important;
            }

            /* Dark themed text areas & inputs */
            textarea, input {
                background-color: #080d14 !important;
                color: #e2e8f0 !important;
                border: 1px solid var(--dna-border) !important;
                border-radius: 8px !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )



def clean_dna(text: str) -> str:
    return "".join(ch for ch in text.upper() if ch in {"A", "C", "G", "T"})


def sequence_to_kmers(seq: str, k: int, stride: int = 1) -> List[str]:
    if len(seq) < k:
        return []
    return [seq[i : i + k] for i in range(0, len(seq) - k + 1, stride)]


def decode_kmers(kmer_list: List[str]) -> str:
    if not kmer_list:
        return ""
    dna = kmer_list[0]
    for kmer in kmer_list[1:]:
        dna += kmer[-1]
    return dna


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
        if column:
            consensus_chars.append(Counter(column).most_common(1)[0][0])
    return "".join(consensus_chars)


@st.cache_resource(show_spinner=False)
def load_checkpoint_model() -> Tuple[DNATransformerSeq2Seq, Dict[str, int], Dict[int, str], Dict, torch.device]:
    ckpt_path = ROOT / "src" / "dna_seq2seq.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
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
    return model, tok2idx, idx2tok, cfg, device


@torch.no_grad()
def beam_search_candidates(
    model: DNATransformerSeq2Seq,
    tok2idx: Dict[str, int],
    idx2tok: Dict[int, str],
    mutated: str,
    k: int,
    max_len: int,
    beam_width: int,
    length_penalty: float,
    device: torch.device,
) -> List[Tuple[str, float]]:
    bos_idx = tok2idx["<bos>"]
    eos_idx = tok2idx["<eos>"]
    pad_idx = tok2idx["<pad>"]
    unk_idx = tok2idx.get("<unk>", -1)

    src_kmers = sequence_to_kmers(mutated, k, stride=1)
    if not src_kmers:
        raise ValueError(f"Input sequence length must be at least {k}.")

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

            for lp, token_idx in zip(top_log_probs.tolist(), top_idx.tolist()):
                next_tokens = tokens + [token_idx]
                candidates.append((next_tokens, score + lp, token_idx == eos_idx))

        def rank_key(item: Tuple[List[int], float, bool]) -> float:
            toks, sc, _ = item
            decoded_len = max(1, len(toks) - 1)
            return sc / (decoded_len ** length_penalty)

        candidates.sort(key=rank_key, reverse=True)
        beams = candidates[:beam_width]
        if all(ended for _, _, ended in beams):
            break

    ranked = sorted(beams, key=lambda x: x[1] / (max(1, len(x[0]) - 1) ** length_penalty), reverse=True)
    output: List[Tuple[str, float]] = []
    for tokens, score, _ in ranked:
        kmers = tokens_to_kmers(tokens, idx2tok, bos_idx, eos_idx, pad_idx)
        output.append((decode_kmers(kmers), score))
    return output


def dna_html(seq: str) -> str:
    parts: List[str] = []
    for ch in seq:
        if ch in DNA_COLORS:
            parts.append(f'<span class="dna-base dna-{ch}">{ch}</span>')
        else:
            parts.append(f'<span class="dna-base">{ch}</span>')
    return "".join(parts)


def render_sequence(title: str, seq: str) -> None:
    st.markdown(f"**{title}**")
    st.markdown(f'<div class="dna-seq">{dna_html(seq)}</div>', unsafe_allow_html=True)


def build_alignment_rows(mutated: str, predicted: str, truth: str = "") -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    max_len = max(len(mutated), len(predicted), len(truth))
    for i in range(max_len):
        m = mutated[i] if i < len(mutated) else "-"
        p = predicted[i] if i < len(predicted) else "-"
        row = {
            "Pos": i + 1,
            "Mutated": m,
            "Predicted": p,
            "Match": "Yes" if m == p else "No",
        }
        if truth:
            t = truth[i] if i < len(truth) else "-"
            row["Ground Truth"] = t
            row["Pred==Truth"] = "Yes" if p == t else "No"
        rows.append(row)
    return rows


def levenshtein(a: str, b: str) -> int:
    n, m = len(a), len(b)
    if n < m:
        a, b = b, a
        n, m = m, n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_pair_metrics(pred: str, truth: str) -> Dict[str, float]:
    max_len = max(len(pred), len(truth))
    if max_len == 0:
        return {"char_acc": 1.0, "exact": 1.0, "lev": 0.0}

    correct = 0
    for i in range(max_len):
        p = pred[i] if i < len(pred) else ""
        t = truth[i] if i < len(truth) else ""
        if p == t:
            correct += 1

    return {
        "char_acc": correct / max_len,
        "exact": 1.0 if pred == truth else 0.0,
        "lev": float(levenshtein(pred, truth)),
    }


def parse_uploaded_csv(file_bytes: bytes) -> List[Dict[str, str]]:
    decoded = file_bytes.decode("utf-8")
    reader = csv.DictReader(io.StringIO(decoded))
    rows = []
    for row in reader:
        mutated = clean_dna((row.get("mutated") or row.get("Mutated") or "").strip())
        ancestor = clean_dna((row.get("ancestor") or row.get("Ancestor") or "").strip())
        if mutated:
            rows.append({"mutated": mutated, "ancestor": ancestor})
    return rows


def parameter_count(model: DNATransformerSeq2Seq) -> int:
    return sum(p.numel() for p in model.parameters())


def format_metric(value: float) -> str:
    return f"{value * 100:.2f}%"
