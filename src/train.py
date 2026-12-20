"""Train Model 1 (GRU) or Model 2 (Transformer) on the bilingual dialogue data.

python -m src.train --model gru         --out runs/gru
python -m src.train --model transformer --out runs/transformer --lr 7e-4 --warmup 800
Features: Adam(W), grad clipping, warmup+inverse-sqrt or constant LR, label smoothing, early stopping on
validation loss, best checkpoint saved, loss history json + loss-curve png, timing and parameter count.
"""
import argparse, math, time
from pathlib import Path
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from .data import load_split
from .registry import build_model
from .tokenizer import SPTokenizer, PAD, BOS, EOS
from .utils import set_seed, get_device, count_params, save_json


class PairDataset(Dataset):
    """src = [<lang>] + last (max_src-1) context tokens ; tgt = [BOS] response [EOS]."""
    def __init__(self, df, tok, max_src=64, max_tgt=48):
        self.items = []
        for c, r, l in zip(df.context, df.response, df.lang):
            s = [tok.lang_id(l)] + tok.encode(c)[-(max_src - 1):]
            t = tok.encode(r)[: max_tgt - 1]
            self.items.append((s, [BOS] + t + [EOS], l))

    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


def collate(batch):
    def pad(seqs):
        m = max(len(s) for s in seqs)
        return torch.tensor([s + [PAD] * (m - len(s)) for s in seqs])
    src, tgt, langs = zip(*batch)
    tgt = pad(list(tgt))
    return pad(list(src)), tgt[:, :-1], tgt[:, 1:], list(langs)


def run_epoch(model, loader, dev, opt=None, sched=None, smoothing=0.0, tf=1.0, clip=1.0, scaler=None):
    train = opt is not None
    model.train(train)
    tot, ntok, tot_s = 0.0, 0, 0.0
    with torch.set_grad_enabled(train):
        for src, tin, tout, _ in loader:
            src, tin, tout = src.to(dev), tin.to(dev), tout.to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=scaler is not None):
                logits = model(src, tin, teacher_forcing=tf) if train else model(src, tin)
            lg = logits.float().reshape(-1, logits.size(-1)); y = tout.reshape(-1)
            loss = F.cross_entropy(lg, y, ignore_index=PAD, label_smoothing=smoothing if train else 0.0)
            if train:
                opt.zero_grad(set_to_none=True)
                if scaler: scaler.scale(loss).backward(); scaler.unscale_(opt)
                else: loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(opt) if scaler else opt.step()
                if scaler: scaler.update()
                if sched: sched.step()
            n = (y != PAD).sum().item()
            tot += F.cross_entropy(lg.detach(), y, ignore_index=PAD, reduction="sum").item()   # plain CE (comparable train/val)
            ntok += n
    return tot / ntok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["gru", "transformer"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=800); ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--smoothing", type=float, default=0.1); ap.add_argument("--teacher_forcing", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=None); ap.add_argument("--max_src", type=int, default=64)
    ap.add_argument("--max_tgt", type=int, default=48); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true"); ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--hp", nargs="*", default=[], help="model hyperparameters as key=value, e.g. n_layers=4 d_model=512")
    a = ap.parse_args()

    set_seed(a.seed); dev = get_device(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tok = SPTokenizer()
    tr, va = load_split("train"), load_split("val")
    if a.max_train: tr = tr.sample(min(a.max_train, len(tr)), random_state=a.seed)
    dl = lambda d, sh: DataLoader(PairDataset(d, tok, a.max_src, a.max_tgt), a.bs, shuffle=sh, collate_fn=collate)
    tl, vl = dl(tr, True), dl(va, False)

    hp = {k: type(v)(x) for k, x in (kv.split("=") for kv in a.hp) for v in [0 if x.isdigit() else 0.0]}
    if a.dropout is not None: hp["dropout"] = a.dropout
    model, cfg = build_model(a.model, tok.vocab_size, **hp); model.to(dev)
    lr = a.lr or (7e-4 if a.model == "transformer" else 1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=a.weight_decay, betas=(0.9, 0.98))
    sched = None
    if a.model == "transformer":   # linear warmup then inverse-sqrt decay (peak = lr)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / a.warmup, math.sqrt(a.warmup / (s + 1))))
    scaler = torch.amp.GradScaler() if (a.amp and dev.type == "cuda") else None
    print(f"{a.model}: {count_params(model):,} params | train={len(tr)} val={len(va)} | device={dev}")

    hist, best, bad, t0 = [], float("inf"), 0, time.time()
    for ep in range(1, a.epochs + 1):
        te = time.time()
        trl = run_epoch(model, tl, dev, opt, sched, a.smoothing, a.teacher_forcing, scaler=scaler)
        val = run_epoch(model, vl, dev)
        hist.append({"epoch": ep, "train_loss": trl, "val_loss": val, "val_ppl": math.exp(val), "sec": time.time() - te})
        print(f"ep {ep:02d} train {trl:.3f} | val {val:.3f} (ppl {math.exp(val):.1f}) | {hist[-1]['sec']:.0f}s")
        if val < best - 1e-4:
            best, bad = val, 0
            torch.save({"state": model.state_dict(), "kind": a.model, "cfg": cfg, "vocab_size": tok.vocab_size}, out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience: print("early stopping"); break
    meta = {"args": vars(a), "cfg": cfg, "params": count_params(model), "best_val_loss": best,
            "train_seconds": time.time() - t0, "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0}
    save_json({"history": hist, "meta": meta}, out / "history.json")
    plot_curves(hist, out / "loss_curves.png", a.model)


def plot_curves(hist, path, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    e = [h["epoch"] for h in hist]
    plt.figure(figsize=(5, 3.5)); plt.plot(e, [h["train_loss"] for h in hist], label="train"); plt.plot(e, [h["val_loss"] for h in hist], label="val")
    plt.xlabel("epoch"); plt.ylabel("cross-entropy"); plt.title(title); plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


if __name__ == "__main__":
    main()
