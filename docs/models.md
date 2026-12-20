# Models

## GRU seq2seq (Model 1)
A bidirectional GRU encoder reads the message. A GRU decoder writes the reply one token at a time and uses Bahdanau additive attention to look back at the encoder states. It is the fastest and smallest model but struggles with long context and tends to produce short generic replies.

## Transformer from scratch (Model 2)
An encoder-decoder Transformer implemented by hand in PyTorch: scaled dot-product attention, multi-head attention, sinusoidal positional encoding, feed-forward layers, padding and causal masks. It is trained from random initialisation on the dialogue data only. It trains faster than the GRU per epoch on a GPU but needs more data to shine.

## Fine-tuned mT5 (Model 3)
google/mt5-small is a pretrained multilingual text-to-text Transformer. We fine-tune it on the same data. It usually gives the most fluent and relevant replies in both languages because it already knows both languages, but it is the largest model and the slowest to run.

## Tokenizers
Models 1 and 2 share a 16,000-piece SentencePiece BPE vocabulary trained on both languages. Model 3 uses the mT5 SentencePiece tokenizer with about 250,000 pieces. The language tag token is added at the start of the input so the model answers in the right language.
