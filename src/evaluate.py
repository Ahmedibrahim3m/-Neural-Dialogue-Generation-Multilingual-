"""Evaluate the three models on the test set: relevance (BLEU/chrF, optional semantic similarity),
diversity (distinct-n, most-common-reply share), coherence proxy (language consistency, length) +
human-evaluation sheet, test loss/perplexity and latency.

python -m src.evaluate --models gru transformer mt5 --strategy greedy --max_n 1000 [--semantic]
"""
import argparse, math, re, time, random
from collections import Counter
from pathlib import Path
import pandas as pd
import sacrebleu
from .data import load_split, LANGS
from .inference import load_replier
from .utils import save_json

AR, LAT = re.compile(r"[\u0600-\u06FF]"), re.compile(r"[A-Za-z]")


def distinct_n(texts, n):
    grams = [tuple(t.split()[i:i + n]) for t in texts for i in range(max(len(t.split()) - n + 1, 0))]
    return len(set(grams)) / max(len(grams), 1)


def lang_ok(text, lang):
    a, l = len(AR.findall(text)), len(LAT.findall(text))
    return float(a > l) if lang == "ar" else float(l >= a and l > 0)


def metrics_for(hyps, refs, ctxs, lang, embedder=None):
    m = {"n": len(hyps),
         "bleu": sacrebleu.corpus_bleu(hyps, [refs]).score, "chrf": sacrebleu.corpus_chrf(hyps, [refs]).score,
         "distinct1": distinct_n(hyps, 1), "distinct2": distinct_n(hyps, 2),
         "avg_len_words": sum(len(h.split()) for h in hyps) / max(len(hyps), 1),
         "ref_avg_len_words": sum(len(r.split()) for r in refs) / max(len(refs), 1),
         "lang_consistency": sum(lang_ok(h, lang) for h in hyps) / max(len(hyps), 1),
         "empty_rate": sum(not h.strip() for h in hyps) / max(len(hyps), 1),
         "top_reply_share": Counter(hyps).most_common(1)[0][1] / max(len(hyps), 1)}
    if embedder is not None:
        from sentence_transformers import util
        eh, er, ec = (embedder.encode(x, convert_to_tensor=True, normalize_embeddings=True) for x in (hyps, refs, ctxs))
        m["sem_sim_to_ref"] = util.cos_sim(eh, er).diag().mean().item(); m["sem_relevance_to_ctx"] = util.cos_sim(eh, ec).diag().mean().item()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gru", "transformer", "mt5"]); ap.add_argument("--runs", default="runs")
    ap.add_argument("--split", default="test"); ap.add_argument("--strategy", default="greedy", choices=["greedy", "sample", "beam"])
    ap.add_argument("--max_n", type=int, default=None, help="examples per language"); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--semantic", action="store_true"); ap.add_argument("--out", default="results"); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top_p", type=float, default=0.9); ap.add_argument("--temperature", type=float, default=0.8)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    df = load_split(a.split)
    if a.max_n:
        df = pd.concat([df[df.lang == l].sample(min((df.lang == l).sum(), a.max_n), random_state=a.seed) for l in LANGS], ignore_index=True)
    emb = None
    if a.semantic:
        from sentence_transformers import SentenceTransformer
        emb = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    kw = {"top_p": a.top_p, "temperature": a.temperature} if a.strategy == "sample" else {}
    rows, gens = [], {}
    for name in a.models:
        rep = load_replier(name, a.runs); hyps = []; t0 = time.time()
        for i in range(0, len(df), a.bs if a.strategy != "beam" else 16):
            b = df.iloc[i:i + a.bs]
            hyps += rep.reply_batch(list(b.context), list(b.lang), strategy=a.strategy, **kw)
        lat = (time.time() - t0) / len(df)
        gens[name] = hyps
        pd.DataFrame({"lang": df.lang, "context": df.context, "reference": df.response, "hypothesis": hyps}).to_json(
            out / f"gen_{name}_{a.strategy}.jsonl", orient="records", lines=True, force_ascii=False)
        for lang in LANGS + ["all"]:
            sel = (df.lang == lang) if lang != "all" else (df.lang != "")
            idx = list(df.index[sel])
            h, r, c = [hyps[i] for i in idx], list(df.response[sel]), list(df.context[sel])
            m = metrics_for(h, r, c, lang if lang != "all" else "en", emb if lang != "all" else None)
            if lang == "all": m.pop("lang_consistency")
            rows.append({"model": name, "lang": lang, "strategy": a.strategy, "sec_per_example": lat, **m})
        print(name, "done")
    res = pd.DataFrame(rows); res.to_csv(out / f"metrics_{a.strategy}.csv", index=False)
    print(res.round(3).to_string(index=False))
    # human-evaluation sheet (relevance / coherence / fluency, 1-5) on a fixed random sample
    rng = random.Random(a.seed); pick = rng.sample(range(len(df)), min(60, len(df)))
    sheet = pd.DataFrame({"id": pick, "lang": df.lang[pick].values, "context": df.context[pick].values,
                          **{f"{n}_reply": [gens[n][i] for i in pick] for n in a.models},
                          **{f"{n}_{c}": "" for n in a.models for c in ("relevance", "coherence", "fluency")}})
    sheet.to_csv(out / "human_eval_sheet.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
