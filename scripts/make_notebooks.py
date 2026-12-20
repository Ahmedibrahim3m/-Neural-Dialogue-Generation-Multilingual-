"""Builds notebooks/*.ipynb from the cell lists below (keeps notebooks thin: logic lives in src/)."""
import nbformat as nbf
from pathlib import Path

NB = {
"01_data_exploration": [
 ("md", "# 01 - Dataset selection, exploration and preprocessing\nEnglish: EmpatheticDialogues. Arabic: `arbml/arabic_empathetic_conversations`. Goal: audit quality, clean minimally, split without leakage."),
 ("code", "import sys; sys.path.insert(0, '..')\nimport os; os.chdir('..')\nimport pandas as pd\nfrom src import data\nsplits, audits = data.build(max_train=30000, max_eval=2000)\npd.DataFrame(audits).set_index('lang').T"),
 ("md", "**Audit table above:** missing / empty / duplicate / malformed samples *before* cleaning. Discuss each number in the report."),
 ("code", "sizes = data.plot_exploration(splits); sizes"),
 ("code", "from IPython.display import Image, display\nfor f in ['lengths','splits','first_words']: display(Image(f'results/eda/{f}.png'))"),
 ("md", "## Limitations / biases to discuss\n- Arabic data is Modern Standard Arabic (a translation of an English corpus), not natural dialect.\n- Empathetic, emotion-centred topics only; not task-oriented or factual.\n- Single-turn context; crowd-worker style; Western-centric situations.\n- Same-context pairs are kept inside one split (hash split) to avoid leakage."),
 ("code", "from src.tokenizer import train, SPTokenizer\ntr = splits['train']; train(list(tr.context)+list(tr.response), vocab_size=16000)\ntok = SPTokenizer()\nfor s in ['I feel so sad today', 'أشعر بحزن شديد اليوم']: print(tok.sp.encode(s, out_type=str))"),
],
"02_model1_gru_seq2seq": [
 ("md", "# 02 - Model 1: GRU seq2seq with attention\nTrain with `python -m src.train --model gru --out runs/gru` (or run the cell below)."),
 ("code", "import os; os.chdir('..') if os.path.basename(os.getcwd())=='notebooks' else None\n!python -m src.train --model gru --out runs/gru"),
 ("code", "from IPython.display import Image; Image('runs/gru/loss_curves.png')"),
 ("code", "import json; json.load(open('runs/gru/history.json'))['meta']"),
 ("code", "from src.inference import load_replier\nr = load_replier('gru')\nfor s in ['I lost my job last week.', 'أنا سعيد لأنني نجحت في الامتحان']: print(s, '->', r.reply_batch([s])[0])"),
],
"03_model2_transformer_scratch": [
 ("md", "# 03 - Model 2: Transformer from scratch\nComponents: scaled dot-product attention, multi-head attention, positional encoding, FFN, encoder/decoder, masks. Run `pytest -q tests` first."),
 ("code", "import os; os.chdir('..') if os.path.basename(os.getcwd())=='notebooks' else None\n!python -m pytest -q tests\n!python -m src.train --model transformer --out runs/transformer"),
 ("code", "from IPython.display import Image; Image('runs/transformer/loss_curves.png')"),
 ("code", "import torch; from src.transformer import causal_mask, padding_mask\nprint(causal_mask(5, 'cpu')[0,0].int())  # look-ahead mask visualisation"),
 ("code", "from src.inference import load_replier\nr = load_replier('transformer')\nfor strat in ['greedy','beam','sample']: print(strat, r.reply_batch(['My dog is sick.'], strategy=strat))"),
],
"04_model3_mt5_finetune": [
 ("md", "# 04 - Model 3: fine-tuned mT5-small\nTokenizer discussion: mT5 SentencePiece (250k vocab) vs our 16k BPE."),
 ("code", "import os; os.chdir('..') if os.path.basename(os.getcwd())=='notebooks' else None\n!python -m src.finetune_mt5 --out runs/mt5"),
 ("code", "from IPython.display import Image; Image('runs/mt5/loss_curves.png')"),
 ("code", "from transformers import AutoTokenizer\nt = AutoTokenizer.from_pretrained('google/mt5-small')\nfor s in ['I feel so sad today', 'أشعر بحزن شديد اليوم']: print(len(t.tokenize(s)), t.tokenize(s))"),
],
"05_evaluation_and_comparison": [
 ("md", "# 05 - Evaluation and model comparison"),
 ("code", "import os; os.chdir('..') if os.path.basename(os.getcwd())=='notebooks' else None\n!python -m src.evaluate --models gru transformer mt5 --strategy greedy\n!python -m src.evaluate --models gru transformer mt5 --strategy sample --max_n 500"),
 ("code", "import pandas as pd\nm = pd.read_csv('results/metrics_greedy.csv'); m[m.lang!='all'].round(3)"),
 ("code", "import json\nfor n in ['gru','transformer','mt5']:\n    h = json.load(open(f'runs/{n}/history.json'))['meta']; print(n, h['params'], round(h['train_seconds']), 'sec', round(h['best_val_loss'],3))"),
 ("md", "## Qualitative examples\nPick correct / incorrect examples from `results/gen_*_greedy.jsonl` and discuss. Fill `results/human_eval_sheet.csv` (1-5) and average it below."),
 ("code", "import pandas as pd\ngens = {n: pd.read_json(f'results/gen_{n}_greedy.jsonl', lines=True) for n in ['gru','transformer','mt5']}\ngens['gru'].sample(5, random_state=1)[['lang','context','reference']].assign(gru=gens['gru'].hypothesis, transformer=gens['transformer'].hypothesis, mt5=gens['mt5'].hypothesis)"),
]}
Path("notebooks").mkdir(exist_ok=True)
for name, cells in NB.items():
    nb = nbf.v4.new_notebook(); nb.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    nbf.write(nb, f"notebooks/{name}.ipynb")
print("built", list(NB))
