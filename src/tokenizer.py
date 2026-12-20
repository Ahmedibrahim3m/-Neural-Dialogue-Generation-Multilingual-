"""Shared multilingual SentencePiece BPE tokenizer for the two from-scratch models.

One vocabulary for Arabic + English. Special ids: pad=0 unk=1 bos=2 eos=3.
User-defined symbols <en> <ar> <sep> are never split. The language tag <en>/<ar> is the
FIRST source token and tells the model which language to answer in.
CLI: python -m src.tokenizer --train --vocab_size 16000
"""
import argparse, tempfile
from pathlib import Path
import sentencepiece as spm

PAD, UNK, BOS, EOS = 0, 1, 2, 3
MODEL = Path("data/processed/spm_mt.model")


def train(texts, prefix=str(MODEL.with_suffix("")), vocab_size=16000, model_type="bpe"):
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("\n".join(t.replace("\n", " ") for t in texts)); tmp = f.name
    spm.SentencePieceTrainer.train(
        input=tmp, model_prefix=prefix, vocab_size=vocab_size, model_type=model_type,
        character_coverage=0.9999, pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS,
        user_defined_symbols=["<en>", "<ar>", "<sep>"], hard_vocab_limit=False, seed_sentencepiece_size=1000000)


class SPTokenizer:
    def __init__(self, path=MODEL):
        self.sp = spm.SentencePieceProcessor(model_file=str(path))
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = PAD, UNK, BOS, EOS

    @property
    def vocab_size(self): return self.sp.get_piece_size()

    def lang_id(self, lang): return self.sp.piece_to_id(f"<{lang}>")

    def encode(self, text): return self.sp.encode(text)

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS: break
            if i not in (PAD, BOS): out.append(int(i))
        return self.sp.decode(out)


if __name__ == "__main__":
    import pandas as pd
    ap = argparse.ArgumentParser(); ap.add_argument("--train", action="store_true")
    ap.add_argument("--vocab_size", type=int, default=16000); a = ap.parse_args()
    tr = pd.read_json("data/processed/train.jsonl", lines=True)
    train(list(tr.context) + list(tr.response), vocab_size=a.vocab_size)
    t = SPTokenizer(); print("vocab", t.vocab_size, t.sp.encode("I feel أنا سعيد 3ayez", out_type=str))
