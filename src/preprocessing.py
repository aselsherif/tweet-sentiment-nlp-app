"""Text cleaning + Keras tokenization/padding for the RNN and LSTM models.

Pipeline: raw text -> preprocess_text() -> Keras tokenizer -> pad_sequences -> model input.
preprocess_text() mirrors the cleaning used at training time; do not change it
without retraining, or the models will see text in a different form.
"""
import re

import contractions
import emoji
import nltk
import numpy as np
from keras.preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# NLTK resources the cleaner needs: (lookup path, download name)
_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]


def ensure_nltk_data() -> None:
    """Download any missing NLTK resources (needed on a fresh deployment)."""
    for path, name in _NLTK_RESOURCES:
        if not (_nltk_has(path) or _nltk_has(f"{path}.zip")):  # wordnet/omw stay zipped
            nltk.download(name, quiet=True)


def _nltk_has(path: str) -> bool:
    try:
        nltk.data.find(path)
        return True
    except LookupError:
        return False


ensure_nltk_data()

# Built once instead of on every call; same result as in the training notebook.
_NEGATIONS = {"not", "no", "nor", "never"}
_STOP_WORDS = set(stopwords.words("english")) - _NEGATIONS
_LEMMATIZER = WordNetLemmatizer()


def preprocess_text(text: str) -> str:
    """Clean a tweet exactly as was done for RNN/LSTM training."""
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove mentions
    text = re.sub(r"@\w+", "", text)

    # Convert emojis to text
    text = emoji.demojize(text, delimiters=(" ", " "))

    # Expand contractions
    text = contractions.fix(text)

    # Remove hashtag symbol but keep the word
    text = text.replace("#", "")

    # Remove non-alphabetic characters
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize, drop stopwords (keeping negations), lemmatize
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in _STOP_WORDS]
    tokens = [_LEMMATIZER.lemmatize(word) for word in tokens]

    return " ".join(tokens)


def texts_to_padded(texts, tokenizer, max_len: int) -> np.ndarray:
    """Clean, tokenize and pad a list of raw texts for the RNN/LSTM models."""
    cleaned = [preprocess_text(t) for t in texts]
    sequences = tokenizer.texts_to_sequences(cleaned)
    return pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")
