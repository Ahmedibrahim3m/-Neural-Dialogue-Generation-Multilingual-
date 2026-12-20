"""Model 2 - Transformer encoder-decoder implemented from scratch in PyTorch ("Attention Is All You Need").

Implemented by hand: scaled dot-product attention, multi-head attention (split/merge heads),
sinusoidal positional encoding, position-wise feed-forward, encoder layer/stack, decoder layer/stack,
padding mask, causal (look-ahead) mask, cross-attention, label-smoothed training target, incremental decoding.
Only generic building blocks are taken from torch.nn: Linear, Embedding, LayerNorm, Dropout (no
nn.Transformer / nn.TransformerEncoder / nn.TransformerDecoder / nn.MultiheadAttention anywhere).

Design choices (explain in the report): pre-LayerNorm (more stable for small data than post-LN),
shared embedding matrix for source, target and output projection (one shared BPE vocabulary),
embeddings scaled by sqrt(d_model).
Mask convention: boolean, True = position MAY be attended to.
"""
import math
import torch, torch.nn as nn

PAD = 0


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__(); self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):                       # q,k,v: [B,h,T,d_k]
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))   # [B,h,Tq,Tk]
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = self.drop(torch.softmax(scores, dim=-1))
        return attn @ v, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d_k = n_heads, d_model // n_heads
        self.w_q, self.w_k, self.w_v, self.w_o = (nn.Linear(d_model, d_model) for _ in range(4))
        self.attn = ScaledDotProductAttention(dropout)

    def _split(self, x):                                          # [B,T,D] -> [B,h,T,d_k]
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q, k, v = self._split(self.w_q(query)), self._split(self.w_k(key)), self._split(self.w_v(value))
        ctx, self.last_attn = self.attn(q, k, v, mask)
        B, _, T, _ = ctx.shape
        return self.w_o(ctx.transpose(1, 2).contiguous().view(B, T, self.h * self.d_k))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x): return x + self.pe[:, : x.size(1)]


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x): return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d, h, ff, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn, self.ff, self.drop = MultiHeadAttention(d, h, p), FeedForward(d, ff, p), nn.Dropout(p)

    def forward(self, x, src_mask):
        y = self.ln1(x); x = x + self.drop(self.attn(y, y, y, src_mask))
        return x + self.drop(self.ff(self.ln2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d, h, ff, p):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn, self.cross_attn = MultiHeadAttention(d, h, p), MultiHeadAttention(d, h, p)
        self.ff, self.drop = FeedForward(d, ff, p), nn.Dropout(p)

    def forward(self, x, memory, tgt_mask, src_mask):
        y = self.ln1(x); x = x + self.drop(self.self_attn(y, y, y, tgt_mask))          # masked self-attention
        x = x + self.drop(self.cross_attn(self.ln2(x), memory, memory, src_mask))      # encoder-decoder attention
        return x + self.drop(self.ff(self.ln3(x)))


class Encoder(nn.Module):
    def __init__(self, n, d, h, ff, p):
        super().__init__(); self.layers = nn.ModuleList(EncoderLayer(d, h, ff, p) for _ in range(n)); self.ln = nn.LayerNorm(d)

    def forward(self, x, mask):
        for l in self.layers: x = l(x, mask)
        return self.ln(x)


class Decoder(nn.Module):
    def __init__(self, n, d, h, ff, p):
        super().__init__(); self.layers = nn.ModuleList(DecoderLayer(d, h, ff, p) for _ in range(n)); self.ln = nn.LayerNorm(d)

    def forward(self, x, memory, tgt_mask, src_mask):
        for l in self.layers: x = l(x, memory, tgt_mask, src_mask)
        return self.ln(x)


def padding_mask(ids):                                            # [B,T] -> [B,1,1,T]
    return (ids != PAD)[:, None, None, :]


def causal_mask(T, device):                                       # [1,1,T,T] lower-triangular
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None]


class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=4, n_layers=3, d_ff=1024, dropout=0.1, max_len=512):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = PositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.encoder, self.decoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout), Decoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.emb.weight                         # weight tying
        for n, p in self.named_parameters():
            if p.dim() > 1 and "emb" not in n and "out" not in n: nn.init.xavier_uniform_(p)
        nn.init.normal_(self.emb.weight, 0.0, d_model ** -0.5)

    def _embed(self, ids): return self.drop(self.pos(self.emb(ids) * math.sqrt(self.d_model)))

    def encode(self, src):
        src_mask = padding_mask(src)
        return self.encoder(self._embed(src), src_mask), src_mask

    def decode(self, tgt_in, memory, src_mask):
        tgt_mask = padding_mask(tgt_in) & causal_mask(tgt_in.size(1), tgt_in.device)
        return self.out(self.decoder(self._embed(tgt_in), memory, tgt_mask, src_mask))

    def forward(self, src, tgt_in, teacher_forcing=1.0):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)              # [B,T,V]

    # ---- incremental decoding interface (re-runs decoder over the prefix; no KV cache, kept simple) ----
    def init_state(self, src):
        memory, src_mask = self.encode(src)
        return {"memory": memory, "src_mask": src_mask, "prefix": src.new_zeros(src.size(0), 0)}

    def step(self, st, tok):
        prefix = torch.cat([st["prefix"], tok[:, None]], 1)
        logits = self.decode(prefix, st["memory"], st["src_mask"])[:, -1]
        return logits, {**st, "prefix": prefix}

    @staticmethod
    def reorder(st, idx):
        return {k: v.index_select(0, idx) for k, v in st.items()}
