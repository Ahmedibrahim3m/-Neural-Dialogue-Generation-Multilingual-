from .seq2seq_gru import Seq2SeqGRU
from .transformer import Transformer

DEFAULTS = {
    "gru": dict(emb_dim=256, hid=384, layers=2, dropout=0.3),
    "transformer": dict(d_model=256, n_heads=4, n_layers=3, d_ff=1024, dropout=0.1),
}


def build_model(kind, vocab_size, **hp):
    cfg = {**DEFAULTS[kind], **hp}
    return (Seq2SeqGRU if kind == "gru" else Transformer)(vocab_size, **cfg), cfg
