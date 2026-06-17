"""
Generate DNA sequences using the CSV-trained GPT checkpoint.

Usage:
  python generate_csv_sample.py --prompt ATGCGTAC... --length 200 --temperature 1.0 --top_p 0.9

Defaults load:
  - Checkpoint: src/dna_gpt_csv.pt
  - If no prompt is given, uses the first sequence from data/dna_dataset.csv
"""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from model_transformer import DNA_Transformer

ROOT = Path(__file__).resolve().parent
CKPT_PATH = ROOT / "dna_gpt_csv.pt"
DATASET_PATH = ROOT.parent / "data" / "dna_dataset.csv"


def load_model(device):
    ckpt = torch.load(CKPT_PATH, map_location=device)
    vocab = ckpt["vocab"]
    cfg = ckpt["config"]

    model = DNA_Transformer(
        vocab_size=len(vocab),
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        block_size=cfg["block_size"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    stoi = {ch: i for i, ch in enumerate(vocab)}
    itos = {i: ch for i, ch in enumerate(vocab)}
    return model, stoi, itos


def load_default_prompt():
    if not DATASET_PATH.exists():
        return "ATGCGTACGT"  # fallback
    with DATASET_PATH.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            return row["original"][:50]  # take first sample, trim to 50 bases
    return "ATGCGTACGT"


@torch.no_grad()
def generate(model, stoi, itos, prompt, length, temperature, top_p, device):
    idx = torch.tensor([stoi[b] for b in prompt], dtype=torch.long, device=device).unsqueeze(0)
    generated = list(prompt)
    block_size = model.block_size

    for _ in range(length):
        context = idx[:, -block_size:]
        logits = model(context)[:, -1, :]
        logits = torch.clamp(logits, -10, 10) / max(temperature, 1e-5)

        probs = F.softmax(logits, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)

        mask = cumulative > top_p
        mask[..., 1:] = mask[..., :-1].clone()
        mask[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        next_rel = torch.multinomial(sorted_probs, 1)
        next_idx = sorted_idx.gather(-1, next_rel)

        idx = torch.cat([idx, next_idx], dim=1)
        generated.append(itos[next_idx.item()])

    return "".join(generated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default=None, help="Starting DNA string")
    parser.add_argument("--length", type=int, default=200, help="New tokens to generate")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, stoi, itos = load_model(device)

    prompt = args.prompt or load_default_prompt()
    prompt = prompt.upper()
    prompt = "".join([b for b in prompt if b in stoi])
    if len(prompt) < 5:
        raise ValueError("Prompt too short after cleaning; provide a longer prompt.")

    print(f"Device: {device}")
    print(f"Prompt: {prompt}")
    out = generate(
        model=model,
        stoi=stoi,
        itos=itos,
        prompt=prompt,
        length=args.length,
        temperature=args.temperature,
        top_p=args.top_p,
        device=device,
    )
    print("\nGenerated sequence:\n", out)


if __name__ == "__main__":
    main()
