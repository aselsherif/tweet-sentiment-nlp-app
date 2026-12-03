"""Unified prediction interface for all three models.

RNN / LSTM: text -> preprocess_text -> Keras tokenizer -> padding -> model
BERT:       text -> BERT tokenizer -> DistilBERT -> softmax
(No TF-IDF anywhere.)

Every model returns the same structure:
    {"label": "Positive", "confidence": 0.93,
     "distribution": {"Negative": 0.02, "Neutral": 0.05, "Positive": 0.93},
     "model": "LSTM", "cleaned_text": "..."}
"""
import numpy as np

from src.model_loader import BertBundle, KerasBundle, load_model
from src.preprocessing import preprocess_text, texts_to_padded


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _as_probabilities(scores: np.ndarray) -> np.ndarray:
    """Return probabilities, applying softmax only if the model output isn't one already."""
    scores = np.asarray(scores, dtype=np.float64)
    is_prob = np.all(scores >= 0) and np.allclose(scores.sum(axis=-1), 1.0, atol=1e-3)
    return scores if is_prob else _softmax(scores)


def _predict_keras(texts: list[str], bundle: KerasBundle) -> np.ndarray:
    X = texts_to_padded(texts, bundle.tokenizer, bundle.max_len)
    # Calling the model directly is much faster than model.predict() for small inputs
    scores = bundle.model(X, training=False)
    return _as_probabilities(np.asarray(scores))


def _predict_bert(texts: list[str], bundle: BertBundle) -> np.ndarray:
    import torch

    inputs = bundle.tokenizer(
        texts, padding=True, truncation=True, max_length=bundle.max_len, return_tensors="pt"
    )
    with torch.no_grad():
        logits = bundle.model(**inputs).logits
    return torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)


def predict_proba(texts: list[str], model_name: str) -> tuple[np.ndarray, list[str]]:
    """Class probabilities for a batch of texts, plus the label order."""
    bundle = load_model(model_name)
    if isinstance(bundle, BertBundle):
        probs = _predict_bert(texts, bundle)
    else:
        probs = _predict_keras(texts, bundle)
    return probs, bundle.labels


def predict(text: str, model_name: str) -> dict:
    """Predict the sentiment of one tweet with the chosen model ("RNN", "LSTM" or "BERT")."""
    if not text or not text.strip():
        raise ValueError("Please enter some text to analyze.")

    probs, labels = predict_proba([text], model_name)
    probs = probs[0]
    best = int(probs.argmax())
    return {
        "label": labels[best],
        "confidence": float(probs[best]),
        "distribution": {label: float(p) for label, p in zip(labels, probs)},
        "model": model_name,
        # Shown in the UI for RNN/LSTM so users can see what the model actually read
        "cleaned_text": None if model_name == "BERT" else preprocess_text(text),
    }


if __name__ == "__main__":
    # Quick check: python -m src.predictor "your tweet here"
    import sys

    samples = sys.argv[1:] or [
        "Thank you to all the nurses and doctors working so hard, you are heroes! #COVID19",
        "Supermarket shelves are empty, people are panic buying and prices keep rising. Terrible.",
        "The government will announce new lockdown measures tomorrow at 5pm.",
    ]
    for model_name in ("RNN", "LSTM", "BERT"):
        print(f"\n=== {model_name} ===")
        for s in samples:
            r = predict(s, model_name)
            dist = "  ".join(f"{k[:3]} {v:.2f}" for k, v in r["distribution"].items())
            print(f"{r['label']:8s} {r['confidence']:6.1%} | {dist} | {s[:60]}")
