"""Uniform `Replier` interface over the three trained models (used by evaluation, the app and demos)."""
import re
from pathlib import Path
import torch
from .decoding import generate, beam_search
from .registry import build_model
from .tokenizer import SPTokenizer, PAD, BOS
from .train import collate
from .utils import get_device

AR = re.compile(r"[\u0600-\u06FF]")


def detect_lang(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    return "ar" if letters and sum(bool(AR.match(c)) for c in letters) / len(letters) > 0.4 else "en"


class ScratchReplier:
    def __init__(self, kind, run_dir, device=None):
        self.dev = device or get_device(); self.tok = SPTokenizer()
        ck = torch.load(Path(run_dir) / "best.pt", map_location=self.dev)
        self.model, _ = build_model(kind, ck["vocab_size"], **ck["cfg"]); self.model.load_state_dict(ck["state"]); self.model.to(self.dev).eval()

    def _src(self, texts, langs, max_src=64):
        rows = [[self.tok.lang_id(l)] + self.tok.encode(t)[-(max_src - 1):] for t, l in zip(texts, langs)]
        m = max(map(len, rows)); return torch.tensor([r + [PAD] * (m - len(r)) for r in rows], device=self.dev)

    def reply_batch(self, texts, langs=None, strategy="greedy", beam=4, max_len=48, **kw):
        langs = langs or [detect_lang(t) for t in texts]
        src = self._src(texts, langs)
        if strategy == "beam":
            ids = [beam_search(self.model, src[i:i + 1], beam=beam, max_len=max_len) for i in range(len(texts))]
        else:
            ids = generate(self.model, src, max_len=max_len, strategy="greedy" if strategy == "greedy" else "sample", **kw)
        return [self.tok.decode(i) for i in ids]


class HFReplier:
    def __init__(self, run_dir, device=None):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.dev = device or get_device()
        self.tok = AutoTokenizer.from_pretrained(run_dir); self.model = AutoModelForSeq2SeqLM.from_pretrained(run_dir).to(self.dev).eval()

    @torch.no_grad()
    def reply_batch(self, texts, langs=None, strategy="greedy", beam=4, max_len=48, temperature=1.0, top_k=0, top_p=1.0, **kw):
        langs = langs or [detect_lang(t) for t in texts]
        enc = self.tok([f"{l}: {t}" for t, l in zip(texts, langs)], return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.dev)
        g = dict(max_new_tokens=max_len)
        if strategy == "beam": g.update(num_beams=beam, early_stopping=True)
        elif strategy == "sample": g.update(do_sample=True, temperature=temperature, top_k=top_k or 0, top_p=top_p)
        return self.tok.batch_decode(self.model.generate(**enc, **g), skip_special_tokens=True)


def load_replier(name, runs="runs"):
    if name in ("gru", "transformer"): return ScratchReplier(name, Path(runs) / name)
    if name == "mt5": return HFReplier(str(Path(runs) / "mt5" / "best"))
    raise ValueError(name)
