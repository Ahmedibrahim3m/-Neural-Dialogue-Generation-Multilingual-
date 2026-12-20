# Overview

## What the system does
The Multilingual Dialogue Assistant generates a conversational reply to a user message. The reply is written in the same language as the message: English or Arabic. It was trained on everyday, empathetic conversations (EmpatheticDialogues for English and its Arabic counterpart for Arabic), so it is best at friendly, emotional small talk and is not a factual question-answering system.

## Supported languages
English and Arabic. The language is detected automatically from the script of the message (more than 40% Arabic letters means Arabic). You can override it with the language selector in the app.

## The three models
The app exposes three trained models: a GRU sequence-to-sequence model with attention, a Transformer implemented from scratch, and a fine-tuned multilingual mT5 model. See the Models document for the differences.

## Known limitations
The models only see the last message, not the full conversation history. Replies can be generic or repetitive, especially from the small from-scratch models. The Arabic data is Modern Standard Arabic and does not cover Egyptian dialect or Franco-Arabic (Arabizi).
