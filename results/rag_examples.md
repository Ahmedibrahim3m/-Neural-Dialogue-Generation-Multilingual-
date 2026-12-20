# RAG examples

## Q: How do I compare the three models?

- retrieved [0.40] using_app.md > Comparing models
- retrieved [0.27] overview.md > The three models
- retrieved [0.08] faq.md > Why does the app say a model is missing?

**Grounded:** True

Choose Compare all in the Model dropdown to see the replies of the GRU, the Transformer and mT5 side by side for the same message. The app exposes three trained models: a GRU sequence-to-sequence model with attention, a Transformer implemented from scratch, and a fine-tuned multilingual mT5 model. See the Models document for the differences.

Sources: overview.md > The three models; using_app.md > Comparing models

## Q: What is beam search?

- retrieved [0.17] using_app.md > Decoding settings
- retrieved [0.14] faq.md > What data was used?
- retrieved [0.06] overview.md > What the system does

**Grounded:** True

Greedy picks the most likely word at each step and is deterministic. Beam search keeps several candidate replies and picks the best, which is slower but often more coherent. Both are public research datasets; check their licences before redistributing the data.

Sources: faq.md > What data was used?; using_app.md > Decoding settings

## Q: Which tokenizer does mT5 use?

- retrieved [0.31] models.md > Tokenizers
- retrieved [0.11] faq.md > Why are replies sometimes short or generic?
- retrieved [0.08] using_app.md > Decoding settings

**Grounded:** True

Model 3 uses the mT5 SentencePiece tokenizer with about 250,000 pieces. The language tag token is added at the start of the input so the model answers in the right language. Try sampling with a temperature around 0.8 and top-p 0.9, or use the mT5 model, which gives more specific replies.

Sources: faq.md > Why are replies sometimes short or generic?; models.md > Tokenizers

## Q: Why is the reply in the wrong language?

- retrieved [0.48] faq.md > Why is the reply in the wrong language?
- retrieved [0.22] overview.md > Supported languages
- retrieved [0.17] models.md > Tokenizers

**Grounded:** True

The language is auto-detected from the script. Pick the language manually in the language selector. You can override it with the language selector in the app.

Sources: faq.md > Why is the reply in the wrong language?; overview.md > Supported languages

## Q: Does the assistant remember earlier messages?

- retrieved [0.54] faq.md > Does the assistant remember earlier messages?
- retrieved [0.14] overview.md > What the system does
- retrieved [0.13] using_app.md > Asking for help

**Grounded:** True

Each message is answered independently because the models were trained on single-turn context-response pairs. The Multilingual Dialogue Assistant generates a conversational reply to a user message. The reply is written in the same language as the message: English or Arabic.

Sources: faq.md > Does the assistant remember earlier messages?; overview.md > What the system does

## Q: How do I give feedback on a reply?

- retrieved [0.40] using_app.md > Giving feedback
- retrieved [0.11] models.md > GRU seq2seq (Model 1)
- retrieved [0.07] faq.md > Why are replies sometimes short or generic?

**Grounded:** True

After a reply, click Good or Bad. Your rating is appended to results/feedback.csv together with the message, model and reply. A GRU decoder writes the reply one token at a time and uses Bahdanau additive attention to look back at the encoder states.

Sources: models.md > GRU seq2seq (Model 1); using_app.md > Giving feedback

## Q: What is the capital of France?

- retrieved [0.13] overview.md > Known limitations
- retrieved [0.10] overview.md > What the system does
- retrieved [0.09] faq.md > What data was used?

**Grounded:** False

I could not find this in the documentation.
