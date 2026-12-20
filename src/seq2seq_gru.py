"""Model 1 - GRU encoder-decoder with additive (Bahdanau) attention, written from scratch.

Encoder : embedding -> bidirectional GRU (packed sequences) -> outputs [B,T,2H], bridge to decoder init state.
Attention: e_ti = v^T tanh(W_h h_i + W_s s_t) ; a_t = softmax(e_t, masked) ; c_t = sum_i a_ti h_i
Decoder : at every step input = [embedding(y_{t-1}) ; c_{t-1}] -> GRU -> s_t ; c_t = Attn(s_t) ;
          logits = W [s_t ; c_t ; emb(y_{t-1})]
Exposes the same incremental interface as the Transformer (init_state / step / reorder) so one
decoding module (greedy, sampling, beam) serves both models.
"""
import random
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD = 0


class Encoder(nn.Module):
    def __init__(self, emb, hid, layers, dropout):
        super().__init__()
        self.emb = emb
        self.rnn = nn.GRU(emb.embedding_dim, hid, layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.bridge = nn.Linear(2 * hid, hid)
        self.drop = nn.Dropout(dropout); self.layers = layers

    def forward(self, src):
        lengths = (src != PAD).sum(1).clamp(min=1).cpu()
        x = self.drop(self.emb(src))
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        h = h.view(self.layers, 2, src.size(0), -1)                       # [L, dir, B, H]
        h0 = torch.tanh(self.bridge(torch.cat([h[:, 0], h[:, 1]], -1)))   # [L, B, H]
        return out, h0


class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim, att_dim):
        super().__init__()
        self.W_h = nn.Linear(enc_dim, att_dim, bias=False)
        self.W_s = nn.Linear(dec_dim, att_dim, bias=True)
        self.v = nn.Linear(att_dim, 1, bias=False)

    def project(self, enc_out): return self.W_h(enc_out)                 # computed once per source

    def forward(self, s, keys, enc_out, mask):
        e = self.v(torch.tanh(keys + self.W_s(s).unsqueeze(1))).squeeze(-1)   # [B,T]
        e = e.masked_fill(~mask, torch.finfo(e.dtype).min)
        a = torch.softmax(e, -1)
        return torch.bmm(a.unsqueeze(1), enc_out).squeeze(1), a            # context [B,2H]


class Decoder(nn.Module):
    def __init__(self, emb, hid, layers, dropout, vocab):
        super().__init__()
        self.emb = emb
        self.attn = BahdanauAttention(2 * hid, hid, hid)
        self.rnn = nn.GRU(emb.embedding_dim + 2 * hid, hid, layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Linear(hid + 2 * hid + emb.embedding_dim, vocab)
        self.drop = nn.Dropout(dropout)

    def step(self, tok, h, ctx, keys, enc_out, mask):
        e = self.drop(self.emb(tok))                                       # [B,E]
        o, h = self.rnn(torch.cat([e, ctx], -1).unsqueeze(1), h)           # o [B,1,H]
        s = o.squeeze(1)
        ctx, a = self.attn(h[-1], keys, enc_out, mask)
        logits = self.out(self.drop(torch.cat([s, ctx, e], -1)))
        return logits, h, ctx, a


class Seq2SeqGRU(nn.Module):
    def __init__(self, vocab_size, emb_dim=256, hid=384, layers=2, dropout=0.3, tie_embeddings=False):
        super().__init__()
        self.hid, self.layers = hid, layers
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)     # shared src/tgt embedding
        self.encoder = Encoder(self.emb, hid, layers, dropout)
        self.decoder = Decoder(self.emb, hid, layers, dropout, vocab_size)

    def forward(self, src, tgt_in, teacher_forcing=1.0):
        mask = src != PAD
        enc_out, h = self.encoder(src)
        keys = self.decoder.attn.project(enc_out)
        ctx = enc_out.new_zeros(src.size(0), enc_out.size(-1))
        tok, outs = tgt_in[:, 0], []
        for t in range(tgt_in.size(1)):
            logits, h, ctx, _ = self.decoder.step(tok, h, ctx, keys, enc_out, mask)
            outs.append(logits)
            tok = tgt_in[:, t + 1] if (t + 1 < tgt_in.size(1) and random.random() < teacher_forcing) else logits.argmax(-1)
        return torch.stack(outs, 1)                                        # [B,T,V]

    # ---- incremental decoding interface ----
    def init_state(self, src):
        mask = src != PAD
        enc_out, h = self.encoder(src)
        return {"h": h, "ctx": enc_out.new_zeros(src.size(0), enc_out.size(-1)), "enc": enc_out,
                "keys": self.decoder.attn.project(enc_out), "mask": mask}

    def step(self, st, tok):
        logits, h, ctx, _ = self.decoder.step(tok, st["h"], st["ctx"], st["keys"], st["enc"], st["mask"])
        return logits, {**st, "h": h, "ctx": ctx}

    @staticmethod
    def reorder(st, idx):
        return {"h": st["h"].index_select(1, idx), **{k: st[k].index_select(0, idx) for k in ("ctx", "enc", "keys", "mask")}}
