#!/usr/bin/env bash
# Small, controlled hyper-parameter experiments (change ONE thing per run), results in runs/sweep_*/history.json
set -e
for dp in 0.1 0.3; do python -m src.train --model gru --dropout $dp --out runs/sweep_gru_dp$dp; done
for tf in 1.0 0.8; do python -m src.train --model gru --teacher_forcing $tf --out runs/sweep_gru_tf$tf; done
for L in 2 4; do python -m src.train --model transformer --hp n_layers=$L --out runs/sweep_tr_L$L; done
for lr in 3e-4 7e-4 1.5e-3; do python -m src.train --model transformer --lr $lr --out runs/sweep_tr_lr$lr; done
for dp in 0.1 0.3; do python -m src.train --model transformer --dropout $dp --out runs/sweep_tr_dp$dp; done
