#!/usr/bin/env bash
# Full pipeline. On a free Colab/Kaggle T4 expect roughly: GRU ~15-30 min, Transformer ~15-30 min, mT5 ~45-90 min.
set -e
python -m src.data --build --max_train 30000 --max_eval 2000
python -m src.tokenizer --train --vocab_size 16000
python -m src.train --model gru         --out runs/gru
python -m src.train --model transformer --out runs/transformer
python -m src.finetune_mt5 --out runs/mt5
python -m src.evaluate --models gru transformer mt5 --strategy greedy
python -m src.evaluate --models gru transformer mt5 --strategy beam --max_n 300
python -m src.evaluate --models gru transformer mt5 --strategy sample --max_n 500
python -m rag.demo_questions
