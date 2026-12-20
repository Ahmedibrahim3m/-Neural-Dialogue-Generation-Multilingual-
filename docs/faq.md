# FAQ

## Why is the reply in the wrong language?
The language is auto-detected from the script. Very short or mixed-script messages can be misdetected. Pick the language manually in the language selector.

## Why are replies sometimes short or generic?
Dialogue models trained with cross-entropy favour safe, frequent replies. Try sampling with a temperature around 0.8 and top-p 0.9, or use the mT5 model, which gives more specific replies.

## Why does the app say a model is missing?
The app loads the trained checkpoints from the runs folder. Train the model first: runs/gru, runs/transformer and runs/mt5 must exist. See the README for the training commands.

## Can I use a GPU?
Yes. The app and training scripts use CUDA automatically when it is available. mT5 fine-tuning needs a GPU with about 12 GB of memory such as a free Colab or Kaggle T4 with a small batch size.

## Does the assistant remember earlier messages?
No. Each message is answered independently because the models were trained on single-turn context-response pairs.

## What data was used?
English: EmpatheticDialogues. Arabic: the Arabic empathetic conversations dataset published by ARBML. Both are public research datasets; check their licences before redistributing the data.
