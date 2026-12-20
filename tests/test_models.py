"""Sanity tests for the from-scratch components. Run: pytest -q"""
import math, torch
from src.transformer import (ScaledDotProductAttention, MultiHeadAttention, Transformer, causal_mask, padding_mask)
from src.seq2seq_gru import Seq2SeqGRU
from src.decoding import generate, beam_search


def test_attention_matches_manual_softmax():
    torch.manual_seed(0)
    q = k = v = torch.randn(1, 1, 3, 4)
    out, attn = ScaledDotProductAttention()(q, k, v)
    manual = torch.softmax(q[0, 0] @ k[0, 0].T / math.sqrt(4), -1)
    assert torch.allclose(attn[0, 0], manual, atol=1e-6) and torch.allclose(out[0, 0], manual @ v[0, 0], atol=1e-6)


def test_causal_mask_blocks_future():
    m = Transformer(50, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0).eval()
    src = torch.randint(4, 50, (2, 6)); a = torch.randint(4, 50, (2, 5)); b = a.clone(); b[:, -1] = 7
    la, lb = m(src, a), m(src, b)
    assert torch.allclose(la[:, :-1], lb[:, :-1], atol=1e-5)      # earlier positions unaffected by later tokens


def test_padding_is_ignored():
    m = Transformer(50, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0).eval()
    src = torch.randint(4, 50, (1, 5)); tgt = torch.randint(4, 50, (1, 4))
    padded = torch.cat([src, torch.zeros(1, 3, dtype=torch.long)], 1)
    assert torch.allclose(m(src, tgt), m(padded, tgt), atol=1e-5)


def test_mha_shapes():
    x = torch.randn(2, 7, 32); assert MultiHeadAttention(32, 4)(x, x, x, padding_mask(torch.ones(2, 7))).shape == x.shape


def _overfit(model, steps=150):
    torch.manual_seed(0)
    src = torch.randint(4, 40, (8, 6)); tgt = torch.randint(4, 40, (8, 5))
    tin = torch.cat([torch.full((8, 1), 2), tgt], 1); tout = torch.cat([tgt, torch.full((8, 1), 3)], 1)
    opt = torch.optim.Adam(model.parameters(), 3e-3); first = None
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(model(src, tin).reshape(-1, 40), tout.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); first = first or loss.item()
    return first, loss.item(), src, tout


def test_models_can_overfit_and_decode():
    for m in (Transformer(40, d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0), Seq2SeqGRU(40, 32, 64, 1, 0.0)):
        first, last, src, tout = _overfit(m)
        assert last < 0.3 * first
        g = generate(m, src, max_len=8)
        assert g[0][:5] == tout[0, :5].tolist()                    # greedy reproduces memorised target
        assert beam_search(m, src[:1], beam=3, max_len=8)[:5] == tout[0, :5].tolist()
