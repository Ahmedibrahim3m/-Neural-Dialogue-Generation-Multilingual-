"""Documentation-grounded help bot (bonus 5.2).

Pipeline: markdown docs -> chunks (one per '## ' section, with source + heading) -> index ->
retrieve top-k -> extractive answer built ONLY from retrieved text, with citations. If the best
retrieval score is below a threshold the bot refuses instead of guessing (grounding guard).

Retrievers: TF-IDF (word + char n-grams, offline, default) or multilingual sentence embeddings
(--embed, needed for Arabic questions over the English docs).
    python -m rag.rag_bot "How do I compare the models?"
    python -m rag.rag_bot --embed "كيف أقارن بين النماذج؟"
"""
import argparse, re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_chunks(doc_dir="docs"):
    chunks = []
    for f in sorted(Path(doc_dir).glob("*.md")):
        title, body = "", f.read_text(encoding="utf-8")
        for part in re.split(r"\n(?=## )", body):
            lines = part.strip().splitlines()
            if not lines: continue
            if lines[0].startswith("# "): title = lines[0][2:]; lines = lines[1:]
            if lines and lines[0].startswith("## "): head, lines = lines[0][3:], lines[1:]
            else: head = title
            text = " ".join(l.strip() for l in lines if l.strip())
            if text: chunks.append({"source": f.name, "section": head, "text": text})
    return chunks


STOP = set("what which does with from that this have your about into when where would could should there their they them then than the and for are can how why who not you our use using used".split())


def lexical_support(q, text):
    """Grounding guard: at least one content word of the question must occur in the retrieved chunk
    (character n-gram similarity alone gives false positives on out-of-scope questions)."""
    words = {w for w in re.findall(r"\w+", q.lower()) if len(w) > 3 and w not in STOP}
    t = text.lower()
    return any(w in t or w.rstrip("s") in t for w in words)


class DocRAG:
    def __init__(self, doc_dir="docs", embed=False, threshold=None):
        self.chunks = load_chunks(doc_dir); self.embed = embed
        docs = [f"{c['section']}. {c['text']}" for c in self.chunks]
        if embed:
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer(EMB_MODEL); self.X = self.m.encode(docs, normalize_embeddings=True)
            self.threshold = 0.30 if threshold is None else threshold
        else:
            self.v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)
            self.X = self.v.fit_transform(docs); self.threshold = 0.08 if threshold is None else threshold

    def retrieve(self, q, k=3):
        s = (self.X @ self.m.encode([q], normalize_embeddings=True)[0]) if self.embed else cosine_similarity(self.v.transform([q]), self.X)[0]
        top = np.argsort(-s)[:k]
        return [{**self.chunks[i], "score": float(s[i])} for i in top]

    def answer(self, q, k=3, n_sent=3):
        hits = self.retrieve(q, k)
        supported = self.embed or (hits and lexical_support(q, hits[0]["section"] + " " + hits[0]["text"]))
        if not hits or hits[0]["score"] < self.threshold or not supported:
            return {"answer": "I could not find this in the documentation.", "hits": hits, "grounded": False}
        sents = [(s, h) for h in hits[:2] for s in re.split(r"(?<=[.!?])\s+", h["text"]) if len(s) > 15]
        if self.embed: sc = self.m.encode([s for s, _ in sents], normalize_embeddings=True) @ self.m.encode([q], normalize_embeddings=True)[0]
        else: sc = cosine_similarity(self.v.transform([q]), self.v.transform([s for s, _ in sents]))[0]
        best = [sents[i] for i in sorted(np.argsort(-sc)[:n_sent])]
        cites = sorted({f"{h['source']} > {h['section']}" for _, h in best})
        return {"answer": " ".join(s for s, _ in best) + "\n\nSources: " + "; ".join(cites), "hits": hits, "grounded": True}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("question"); ap.add_argument("--embed", action="store_true")
    a = ap.parse_args(); bot = DocRAG(embed=a.embed); r = bot.answer(a.question)
    for h in r["hits"]: print(f"[{h['score']:.2f}] {h['source']} > {h['section']}")
    print("\n" + r["answer"])
