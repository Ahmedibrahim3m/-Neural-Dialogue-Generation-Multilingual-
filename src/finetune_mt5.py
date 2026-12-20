"""Model 3 - fine-tune a pretrained multilingual seq2seq Transformer (default: google/mt5-small).

python -m src.finetune_mt5 --out runs/mt5 [--model_name google/mt5-small] [--epochs 5]
Input format: "<lang>: <context>"  ->  target: response.   mT5 uses its own SentencePiece tokenizer (250k vocab).
Notes: do NOT use fp16 with mT5 (overflow -> NaN); bf16 is enabled automatically when supported.
"""
import argparse, time
from pathlib import Path
import torch
from datasets import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)
from .data import load_split
from .train import plot_curves
from .utils import set_seed, save_json, count_params


def to_ds(df, tok, max_src, max_tgt):
    ds = Dataset.from_dict({"src": [f"{l}: {c}" for c, l in zip(df.context, df.lang)], "tgt": list(df.response)})
    return ds.map(lambda b: {**tok(b["src"], max_length=max_src, truncation=True),
                             "labels": tok(text_target=b["tgt"], max_length=max_tgt, truncation=True)["input_ids"]},
                  batched=True, remove_columns=["src", "tgt"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--model_name", default="google/mt5-small")
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=2); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max_src", type=int, default=128); ap.add_argument("--max_tgt", type=int, default=64)
    ap.add_argument("--patience", type=int, default=2); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_train", type=int, default=None)
    a = ap.parse_args()
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model_name)
    tr, va = load_split("train"), load_split("val")
    if a.max_train: tr = tr.sample(min(a.max_train, len(tr)), random_state=a.seed)
    dtr, dva = to_ds(tr, tok, a.max_src, a.max_tgt), to_ds(va, tok, a.max_src, a.max_tgt)
    args = Seq2SeqTrainingArguments(
        output_dir=str(Path(a.out) / "ckpt"), num_train_epochs=a.epochs, per_device_train_batch_size=a.bs,
        per_device_eval_batch_size=a.bs * 2, gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr,
        weight_decay=0.01, warmup_ratio=0.05, lr_scheduler_type="linear", eval_strategy="epoch", save_strategy="epoch",
        logging_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        save_total_limit=1, bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(), seed=a.seed, report_to="none")
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=dtr, eval_dataset=dva,
                             data_collator=DataCollatorForSeq2Seq(tok, model=model),
                             callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)])
    t0 = time.time(); trainer.train(); secs = time.time() - t0
    trainer.save_model(str(Path(a.out) / "best")); tok.save_pretrained(str(Path(a.out) / "best"))
    log = trainer.state.log_history
    tr_l = {x["epoch"]: x["loss"] for x in log if "loss" in x}; va_l = {x["epoch"]: x["eval_loss"] for x in log if "eval_loss" in x}
    hist = [{"epoch": e, "train_loss": tr_l.get(e), "val_loss": v} for e, v in va_l.items()]
    save_json({"history": hist, "log_history": log, "meta": {"args": vars(a), "params": count_params(model),
              "train_seconds": secs, "best_val_loss": trainer.state.best_metric,
              "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0}}, Path(a.out) / "history.json")
    plot_curves([h for h in hist if h["train_loss"] is not None], Path(a.out) / "loss_curves.png", "mT5 fine-tuning")


if __name__ == "__main__":
    main()
