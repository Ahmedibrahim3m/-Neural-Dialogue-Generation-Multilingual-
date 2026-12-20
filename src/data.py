"""Dataset loading, auditing, cleaning, splitting.

Languages: English (EmpatheticDialogues) + Arabic (arbml/arabic_empathetic_conversations).
Both come from the same everyday/empathetic conversation domain, so differences between
languages are not caused by a domain mismatch. Every example becomes (context, response, lang).

CLI:  python -m src.data --build [--max_train 30000 --max_eval 2000]
"""
import argparse, hashlib, re, unicodedata
from pathlib import Path
import pandas as pd
from .utils import set_seed

LANGS = ["en", "ar"]
SEP = " <sep> "
TATWEEL = "\u0640"
TASHKEEL = re.compile(r"[\u064B-\u0652\u0670]")
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
PROC = Path("data/processed")


# ----------------------------------------------------------------- cleaning
def clean_text(t, lang: str) -> str:
    """Minimal, meaning-preserving cleaning. Punctuation and casing are KEPT on purpose
    (they carry meaning in dialogue: '?' marks questions, '!' marks emotion)."""
    if not isinstance(t, str):
        return ""
    t = t.replace("_comma_", ",")              # artefact of the EmpatheticDialogues csv
    t = unicodedata.normalize("NFKC", t)
    t = t.replace(TATWEEL, "")                 # elongation char, no meaning
    if lang == "ar":
        t = TASHKEEL.sub("", t)                # remove optional diacritics only
    return re.sub(r"\s+", " ", t).strip()


# ----------------------------------------------------------------- loaders
def _hf(path, **kw):
    from datasets import load_dataset
    return load_dataset(path, **kw)


def load_raw(lang: str, ctx_turns: int = 1, local_path: str | None = None) -> pd.DataFrame:
    """Return raw (uncleaned) DataFrame with columns context, response."""
    if local_path:                                       # jsonl/csv with context,response
        df = pd.read_json(local_path, lines=True) if local_path.endswith("jsonl") else pd.read_csv(local_path)
        return df[["context", "response"]]
    if lang == "ar":
        ds = _hf("arbml/arabic_empathetic_conversations")
        df = pd.concat([ds[s].to_pandas() for s in ds.keys()], ignore_index=True)
        return df[["context", "response"]]
    if lang == "en":
        err = None
        for kw in ({"revision": "refs/convert/parquet"}, {}):
            try:
                ds = _hf("facebook/empathetic_dialogues", **kw); break
            except Exception as e:                       # script datasets are blocked in new `datasets`
                err = e
        else:
            raise RuntimeError(f"Could not load English EmpatheticDialogues ({err}). "
                               "Download it manually and pass --en_path (jsonl with context,response).")
        df = pd.concat([ds[s].to_pandas() for s in ds.keys()], ignore_index=True)
        rows = []
        for _, g in df.sort_values(["conv_id", "utterance_idx"]).groupby("conv_id", sort=False):
            utts = [str(u) for u in g["utterance"]]
            for i in range(1, len(utts)):
                rows.append((SEP.join(utts[max(0, i - ctx_turns):i]), utts[i]))
        return pd.DataFrame(rows, columns=["context", "response"])
    raise ValueError(lang)


# ----------------------------------------------------------------- audit (4.1)
def audit(df: pd.DataFrame, lang: str) -> dict:
    """Counts of missing / empty / duplicated / malformed samples BEFORE cleaning."""
    ctx, rsp = df["context"], df["response"]
    other = LATIN_RE if lang == "ar" else ARABIC_RE
    return {
        "lang": lang, "rows": len(df),
        "missing": int(ctx.isna().sum() + rsp.isna().sum()),
        "empty_after_strip": int((ctx.fillna("").str.strip() == "").sum() + (rsp.fillna("").str.strip() == "").sum()),
        "duplicate_pairs": int(df.duplicated(["context", "response"]).sum()),
        "duplicate_contexts": int(df.duplicated("context").sum()),
        "has__comma__artefact": int(ctx.fillna("").str.contains("_comma_").sum() + rsp.fillna("").str.contains("_comma_").sum()),
        "responses_with_foreign_script": int(rsp.fillna("").apply(lambda s: bool(other.search(s))).sum()),
        "response_eq_context": int((ctx == rsp).sum()),
    }


# ----------------------------------------------------------------- build
def _bucket(text: str, seed: int) -> int:
    return int(hashlib.md5(f"{seed}:{text}".encode()).hexdigest(), 16) % 100


def build(max_train=30000, max_eval=2000, seed=42, ctx_turns=1, max_words=60, local=None):
    """Clean, deduplicate, split by CONTEXT hash (no context appears in two splits -> no leakage)."""
    set_seed(seed)
    local = local or {}
    audits, parts = [], []
    for lang in LANGS:
        raw = load_raw(lang, ctx_turns, local.get(lang))
        audits.append(audit(raw, lang))
        df = raw.copy()
        df["context"] = df["context"].map(lambda t: clean_text(t, lang))
        df["response"] = df["response"].map(lambda t: clean_text(t, lang))
        df = df[(df.context != "") & (df.response != "")].drop_duplicates(["context", "response"])
        df = df[(df.context.str.split().str.len() <= max_words * ctx_turns) & (df.response.str.split().str.len() <= max_words)]
        df["lang"] = lang
        b = df["context"].map(lambda t: _bucket(t, seed))
        df["split"] = pd.cut(b, [-1, 79, 89, 99], labels=["train", "val", "test"]).astype(str)
        parts.append(df)
    full = pd.concat(parts, ignore_index=True)
    out = {}
    for split, cap in (("train", max_train), ("val", max_eval), ("test", max_eval)):
        chunks = []
        for lang in LANGS:
            d = full[(full.split == split) & (full.lang == lang)]
            chunks.append(d.sample(min(len(d), cap), random_state=seed))
        out[split] = pd.concat(chunks, ignore_index=True).drop(columns="split")
        PROC.mkdir(parents=True, exist_ok=True)
        out[split].to_json(PROC / f"{split}.jsonl", orient="records", lines=True, force_ascii=False)
    pd.DataFrame(audits).to_csv(PROC / "audit.csv", index=False)
    return out, audits


def load_split(split: str) -> pd.DataFrame:
    return pd.read_json(PROC / f"{split}.jsonl", lines=True)


def plot_exploration(splits: dict, outdir="results/eda"):
    import matplotlib.pyplot as plt
    Path(outdir).mkdir(parents=True, exist_ok=True)
    tr = splits["train"].copy()
    tr["ctx_len"] = tr.context.str.split().str.len(); tr["rsp_len"] = tr.response.str.split().str.len()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for lang in LANGS:
        d = tr[tr.lang == lang]
        ax[0].hist(d.ctx_len, bins=40, alpha=.6, label=lang); ax[1].hist(d.rsp_len, bins=40, alpha=.6, label=lang)
    ax[0].set_title("Context length (words)"); ax[1].set_title("Response length (words)"); ax[0].legend()
    fig.tight_layout(); fig.savefig(f"{outdir}/lengths.png", dpi=150); plt.close(fig)
    sizes = pd.DataFrame({s: d.groupby("lang").size() for s, d in splits.items()})
    ax = sizes.plot(kind="bar", figsize=(5, 3.5), title="Examples per split/language"); ax.figure.tight_layout()
    ax.figure.savefig(f"{outdir}/splits.png", dpi=150); plt.close(ax.figure)
    top = {}
    for lang in LANGS:
        top[lang] = tr[tr.lang == lang].response.str.split().str[0].value_counts().head(15)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for a, lang in zip(ax, LANGS):
        top[lang][::-1].plot(kind="barh", ax=a, title=f"Most common first response word ({lang})")
    fig.tight_layout(); fig.savefig(f"{outdir}/first_words.png", dpi=150); plt.close(fig)
    return sizes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--max_train", type=int, default=30000)
    ap.add_argument("--max_eval", type=int, default=2000)
    ap.add_argument("--ctx_turns", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--en_path"); ap.add_argument("--ar_path")
    a = ap.parse_args()
    s, aud = build(a.max_train, a.max_eval, a.seed, a.ctx_turns, local={"en": a.en_path, "ar": a.ar_path})
    print(pd.DataFrame(aud).T); print({k: len(v) for k, v in s.items()})
