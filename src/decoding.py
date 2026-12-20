"""Autoregressive decoding strategies shared by both from-scratch models:
greedy, temperature / top-k / top-p (nucleus) sampling (batched) and beam search (one example)."""
import torch
import torch.nn.functional as F
from .tokenizer import BOS, EOS, PAD


def _filter(logits, top_k=0, top_p=1.0):
    if top_k and top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1)))[0][..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sl, si = torch.sort(logits, descending=True)
        cum = torch.cumsum(F.softmax(sl, -1), -1)
        remove = cum - F.softmax(sl, -1) > top_p                 # keep first token that crosses p
        sl = sl.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, si, sl)
    return logits


@torch.no_grad()
def generate(model, src, max_len=48, strategy="greedy", temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0):
    """src [B,T] -> list of token-id lists. strategy in {'greedy','sample'}."""
    model.eval()
    B, dev = src.size(0), src.device
    st = model.init_state(src)
    tok = torch.full((B,), BOS, dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    out = torch.zeros(B, 0, dtype=torch.long, device=dev)
    for _ in range(max_len):
        logits, st = model.step(st, tok)
        logits[:, PAD] = float("-inf"); logits[:, BOS] = float("-inf")
        if repetition_penalty != 1.0 and out.size(1):
            seen = logits.gather(1, out)
            logits = logits.scatter(1, out, torch.where(seen > 0, seen / repetition_penalty, seen * repetition_penalty))
        if strategy == "greedy":
            nxt = logits.argmax(-1)
        else:
            nxt = torch.multinomial(F.softmax(_filter(logits / max(temperature, 1e-5), top_k, top_p), -1), 1).squeeze(1)
        nxt = nxt.masked_fill(done, PAD)
        out = torch.cat([out, nxt[:, None]], 1)
        done |= nxt == EOS
        if done.all(): break
        tok = nxt.masked_fill(done, EOS)
    return [[t for t in row if t not in (PAD,)] for row in out.tolist()]


@torch.no_grad()
def beam_search(model, src, beam=4, max_len=48, alpha=0.7):
    """src [1,T]. Length-normalised score = logp / len^alpha."""
    model.eval()
    dev = src.device
    st = model.init_state(src)
    seqs = torch.full((1, 1), BOS, dtype=torch.long, device=dev)
    scores = torch.zeros(1, device=dev)
    finished = []
    for _ in range(max_len):
        logits, st = model.step(st, seqs[:, -1])
        logits[:, PAD] = float("-inf"); logits[:, BOS] = float("-inf")
        logp = F.log_softmax(logits, -1); V = logp.size(-1)
        top = (scores[:, None] + logp).view(-1).topk(min(2 * beam, scores.numel() * V))
        keep_b, keep_t, keep_s = [], [], []
        for sc, flat in zip(top.values.tolist(), top.indices.tolist()):
            b, t = divmod(flat, V)
            if t == EOS:
                ids = seqs[b, 1:].tolist(); finished.append((sc / (max(len(ids), 1) ** alpha), ids))
            else:
                keep_b.append(b); keep_t.append(t); keep_s.append(sc)
            if len(keep_b) == beam: break
        if len(finished) >= beam or not keep_b: break
        idx = torch.tensor(keep_b, device=dev)
        st = model.reorder(st, idx)
        seqs = torch.cat([seqs[idx], torch.tensor(keep_t, device=dev)[:, None]], 1)
        scores = torch.tensor(keep_s, device=dev)
    if not finished:
        finished = [(scores[0].item(), seqs[0, 1:].tolist())]
    return max(finished, key=lambda x: x[0])[1]
