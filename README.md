# Tweet Sentiment Analyzer

A Streamlit app that classifies a tweet as **Positive**, **Negative** or **Neutral** using one of three pre-trained models: **RNN**, **LSTM** or **BERT** (DistilBERT). The models were trained on the Coronavirus tweets NLP dataset.

The app shows:
- the predicted sentiment
- the prediction confidence
- the probability of each class

## Models

| Model | Input pipeline | Test accuracy* |
|---|---|---|
| RNN | text → cleaning → Keras tokenizer → padding (100, post) → SimpleRNN | 40.7% |
| LSTM | text → cleaning → Keras tokenizer → padding (100, post) → Bidirectional LSTM | 81.7% |
| BERT | text → DistilBERT tokenizer → fine-tuned DistilBERT → softmax | 87.0% |

\*On `Corona_NLP_test.csv` (3,798 tweets), with the 5 original labels merged into 3.

No TF-IDF is used anywhere in the app.

> **Known issue: RNN.** The saved `rnn_model.keras` gives the same output for every tweet (≈ 37% Negative, 18% Neutral, 45% Positive), so it always predicts *Positive*. This comes from training, not from the app. The usual fix is to retrain with `padding="pre"` or `Embedding(..., mask_zero=True)`. Replace `saved_models/rnn_model.keras` with the new model; no code changes are needed.

## Project structure

```
sentiment_nlp_app/
├── app.py                  # Streamlit UI
├── src/
│   ├── preprocessing.py    # tweet cleaning (same as training) + tokenize/pad
│   ├── model_loader.py     # cached, on-demand model loading
│   ├── predictor.py        # one predict() for RNN, LSTM and BERT
│   └── styles.py           # custom CSS
├── tests/test_app.py       # end-to-end test of the app
├── saved_models/           # pre-trained models and tokenizers
│   ├── rnn_model.keras, lstm_model.keras
│   ├── keras_tokenizer.pkl, label_encoder.pkl, sequence_config.json
│   ├── bert_sentiment_model/   # DistilBERT weights + tokenizer
│   └── bert_label_config.json
├── .streamlit/config.toml  # theme
├── requirements.txt        # pinned versions
└── .python-version         # 3.12
```

## Run locally

Requires **Python 3.12**.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

- **First start** downloads the NLTK data (punkt, stopwords, wordnet) automatically. This is one time only.
- **First prediction** with each model takes a few seconds to load it. After that the model is cached.

### Test

```bash
python -m tests.test_app
```

This runs the app headless and checks:
- empty-input handling
- the sample-tweet buttons
- predictions with all three models

## Deployment (Streamlit Community Cloud)

1. Push the project to GitHub, including `saved_models/` (see the next section on model size).
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the repo with main file `app.py`.
3. In **Advanced settings**, choose **Python 3.12**.

On Linux, `requirements.txt` installs the CPU-only PyTorch wheel directly. This avoids downloading about 2 GB of CUDA libraries the app doesn't need. Other platforms get the normal wheel.

Note: an `--extra-index-url` for the PyTorch index isn't used on purpose. Streamlit Cloud installs with `uv`, which would then look up NumPy on that index too, and the pinned NumPy version isn't there, so the install would fail.

### Model size

| File | Size |
|---|---|
| `bert_sentiment_model/model.safetensors` | 268 MB |
| `lstm_model.keras` | 33 MB |
| `rnn_model.keras` | 30 MB |

GitHub rejects files over 100 MB, so track the BERT weights with **Git LFS**:

```bash
git lfs install
git lfs track "saved_models/bert_sentiment_model/model.safetensors"
git add .gitattributes
```

`training_args.bin` isn't needed at inference time and can be left out.

### Memory

With TensorFlow, PyTorch and all three models loaded, peak memory measured locally was about **1.2 GB**. Models load only when picked, so a session that uses one model needs less. Check your host's memory limit against this figure.

If the app runs out of memory, options include:
- hosting the BERT model on the Hugging Face Hub and loading it from there
- deploying on a larger host such as Hugging Face Spaces or Render

## Notes

- `scikit-learn` is pinned to **1.6.1** because `label_encoder.pkl` was saved with that version.
- The cleaning in `src/preprocessing.py` must stay identical to the training notebook. Changing it lowers RNN/LSTM accuracy without raising any error.
