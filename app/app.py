"""Interactive app (bonus 5.1): chat with / compare the three REAL trained models + RAG help tab.
python app/app.py [--runs runs] [--share]"""
import argparse, csv, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gradio as gr
from src.inference import load_replier, detect_lang
from rag.rag_bot import DocRAG

NAMES = {"GRU + attention": "gru", "Transformer (scratch)": "transformer", "mT5 (fine-tuned)": "mt5"}
_cache, _runs = {}, "runs"


def get(name):
    if name not in _cache:
        _cache[name] = load_replier(name, _runs)
    return _cache[name]


def respond(msg, model, lang, strategy, temperature, top_p):
    if not msg.strip(): return "", "", ""
    lang = detect_lang(msg) if lang == "auto" else lang
    kw = {"temperature": temperature, "top_p": top_p} if strategy == "sample" else {}
    names = list(NAMES) if model == "Compare all" else [model]
    outs = []
    for n in names:
        try:
            t0 = time.time(); r = get(NAMES[n]).reply_batch([msg], [lang], strategy=strategy, **kw)[0]
            outs.append(f"**{n}** ({time.time() - t0:.2f}s, lang={lang})\n\n{r}")
        except FileNotFoundError:
            outs.append(f"**{n}**: model not found in `{_runs}/`. Train it first (see README).")
    return "\n\n---\n\n".join(outs), msg, "\n".join(outs)


def feedback(rating, msg, reply, model):
    Path("results").mkdir(exist_ok=True); new = not Path("results/feedback.csv").exists()
    with open("results/feedback.csv", "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); new and w.writerow(["time", "model", "message", "reply", "rating"]); w.writerow([time.ctime(), model, msg, reply, rating])
    return f"Thanks! Saved rating: {rating}"


def build_ui():
    rag = DocRAG(embed=False)
    with gr.Blocks(title="Multilingual Dialogue Assistant") as ui:
        gr.Markdown("# Multilingual Dialogue Assistant (English / العربية)")
        with gr.Tab("Chat"):
            msg = gr.Textbox(label="Your message", placeholder="I lost my job last week...  /  أشعر بالحزن اليوم")
            with gr.Row():
                model = gr.Dropdown(["Compare all"] + list(NAMES), value="Compare all", label="Model")
                lang = gr.Radio(["auto", "en", "ar"], value="auto", label="Language")
                strategy = gr.Radio(["greedy", "beam", "sample"], value="greedy", label="Decoding")
            with gr.Row():
                temp = gr.Slider(0.3, 1.5, 0.8, label="Temperature (sample)"); topp = gr.Slider(0.5, 1.0, 0.9, label="Top-p (sample)")
            out = gr.Markdown(); last_msg, last_reply = gr.State(""), gr.State("")
            gr.Button("Submit", variant="primary").click(respond, [msg, model, lang, strategy, temp, topp], [out, last_msg, last_reply])
            with gr.Row():
                good, bad = gr.Button("Good"), gr.Button("Bad"); note = gr.Markdown()
            good.click(lambda m, r, md: feedback("good", m, r, md), [last_msg, last_reply, model], note)
            bad.click(lambda m, r, md: feedback("bad", m, r, md), [last_msg, last_reply, model], note)
        with gr.Tab("Help (RAG)"):
            q = gr.Textbox(label="Ask about the app"); a = gr.Markdown(); src = gr.Dataframe(headers=["score", "source", "section"], label="Retrieved chunks")
            def ask(question):
                r = rag.answer(question); return r["answer"], [[round(h["score"], 2), h["source"], h["section"]] for h in r["hits"]]
            q.submit(ask, q, [a, src])
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs"); ap.add_argument("--share", action="store_true"); a = ap.parse_args()
    _runs = a.runs; build_ui().launch(share=a.share)


#Set-Location "C:\Users\User\Desktop\project nlp\dialogue-nlp"
#python .\app\app.py