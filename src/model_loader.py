"""Cached loading of the RNN, LSTM and DistilBERT models and their artifacts.

Each model is loaded only when first selected, then kept in memory by
st.cache_resource, so switching models or predicting again is instant.
"""
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # hide TensorFlow C++ startup noise

import streamlit as st

MODELS_DIR = Path(__file__).resolve().parent.parent / "saved_models"
BERT_DIR = MODELS_DIR / "bert_sentiment_model"

# Name shown in the dropdown -> Keras model file
KERAS_MODEL_FILES = {
    "RNN": "rnn_model.keras",
    "LSTM": "lstm_model.keras",
}
BERT_NAME = "BERT"
AVAILABLE_MODELS = [*KERAS_MODEL_FILES, BERT_NAME]


@dataclass
class KerasBundle:
    """Everything needed to run the RNN or LSTM pipeline."""

    name: str
    model: Any
    tokenizer: Any  # keras legacy Tokenizer
    max_len: int
    labels: list[str]  # index -> class name


@dataclass
class BertBundle:
    """Everything needed to run the DistilBERT pipeline."""

    name: str
    model: Any  # transformers AutoModelForSequenceClassification
    tokenizer: Any  # transformers AutoTokenizer
    max_len: int
    labels: list[str]  # index -> class name


@st.cache_resource(show_spinner=False)
def _load_keras_shared() -> tuple[Any, int, list[str]]:
    """Tokenizer, sequence length and labels shared by RNN and LSTM."""
    with open(MODELS_DIR / "keras_tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open(MODELS_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    config = json.loads((MODELS_DIR / "sequence_config.json").read_text())
    return tokenizer, int(config["max_len"]), [str(c) for c in label_encoder.classes_]


@st.cache_resource(show_spinner=False)
def load_keras_model(name: str) -> KerasBundle:
    """Load the RNN or LSTM model with its tokenizer and labels."""
    import keras

    if name not in KERAS_MODEL_FILES:
        raise ValueError(f"Unknown Keras model: {name}")
    tokenizer, max_len, labels = _load_keras_shared()
    model = keras.saving.load_model(MODELS_DIR / KERAS_MODEL_FILES[name], compile=False)
    return KerasBundle(name=name, model=model, tokenizer=tokenizer, max_len=max_len, labels=labels)


@st.cache_resource(show_spinner=False)
def load_bert_model() -> BertBundle:
    """Load the fine-tuned DistilBERT model, its tokenizer and labels (CPU, eval mode)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    label_config = json.loads((MODELS_DIR / "bert_label_config.json").read_text())
    id2label = {int(k): v for k, v in label_config["id2label"].items()}
    labels = [id2label[i] for i in range(len(id2label))]

    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
    model.eval()
    # Store the real class names on the model too (its config only has LABEL_0..2)
    model.config.id2label = id2label
    model.config.label2id = {v: k for k, v in id2label.items()}

    max_len = min(int(getattr(tokenizer, "model_max_length", 512)), 512)
    return BertBundle(name=BERT_NAME, model=model, tokenizer=tokenizer, max_len=max_len, labels=labels)


def load_model(name: str) -> KerasBundle | BertBundle:
    """Load any model by its dropdown name ("RNN", "LSTM" or "BERT")."""
    if name == BERT_NAME:
        return load_bert_model()
    return load_keras_model(name)
