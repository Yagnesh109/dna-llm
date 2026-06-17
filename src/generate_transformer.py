import torch
import torch.nn.functional as F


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
    stoi,
    itos,
    k=3,
    max_new_tokens=200,
    temperature=1.2,
    top_p=0.9,
    top_k=None,
    repetition_penalty=1.05,
    block_size=32,
):
    model.eval()
    # tokenize start_seq into k-mers
    seq = [start_seq[i : i + k] for i in range(len(start_seq) - k + 1)]
    idx = torch.tensor([stoi[s] for s in seq], dtype=torch.long).unsqueeze(0)

    generated = seq.copy()
    for _ in range(max_new_tokens):
        idx_window = idx[:, -block_size:]

        logits = model(idx_window)
        logits = logits[:, -1, :]
        logits = torch.clamp(logits, -10, 10)
        logits = logits / max(temperature, 1e-5)

        if top_k is not None and top_k > 0:
            topk_vals, topk_idx = torch.topk(logits, k=min(top_k, logits.size(-1)))
            probs = F.softmax(topk_vals, dim=-1)
            next_token_rel = torch.multinomial(probs, 1)
            next_idx = topk_idx.gather(-1, next_token_rel)
        else:
            probs = F.softmax(logits, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = sorted_probs.cumsum(dim=-1)

            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False

            filtered_probs = sorted_probs.masked_fill(sorted_indices_to_remove, 0.0)
            norm = filtered_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            filtered_probs = filtered_probs / norm

            last_token = idx[:, -1:]
            repeat_mask = sorted_indices == last_token
            penalized = filtered_probs / repetition_penalty
            filtered_probs = torch.where(repeat_mask, penalized, filtered_probs)
            filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            next_token_rel = torch.multinomial(filtered_probs, 1)
            next_idx = sorted_indices.gather(-1, next_token_rel)

        idx = torch.cat([idx, next_idx], dim=1)
        generated.append(itos[next_idx.item()])

    return decode_kmers(generated)
