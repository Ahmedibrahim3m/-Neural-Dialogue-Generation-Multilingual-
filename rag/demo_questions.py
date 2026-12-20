"""Writes results/rag_examples.md: retrieval trace + answer for sample questions (incl. an unanswerable one)."""
import argparse
from pathlib import Path
from .rag_bot import DocRAG

Q = ["How do I compare the three models?", "What is beam search?", "Which tokenizer does mT5 use?",
     "Why is the reply in the wrong language?", "Does the assistant remember earlier messages?",
     "How do I give feedback on a reply?", "What is the capital of France?"]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--embed", action="store_true"); a = ap.parse_args()
    bot, out = DocRAG(embed=a.embed), ["# RAG examples\n"]
    for q in Q:
        r = bot.answer(q); out.append(f"## Q: {q}\n")
        out += [f"- retrieved [{h['score']:.2f}] {h['source']} > {h['section']}" for h in r["hits"]]
        out.append(f"\n**Grounded:** {r['grounded']}\n\n{r['answer']}\n")
    Path("results").mkdir(exist_ok=True); Path("results/rag_examples.md").write_text("\n".join(out), encoding="utf-8"); print("\n".join(out))
