"""Streamlit entry point for the tweet sentiment app.

Run with:  streamlit run app.py
"""
import altair as alt
import pandas as pd
import streamlit as st

from src.model_loader import AVAILABLE_MODELS, load_model
from src.predictor import predict
from src.styles import CSS

st.set_page_config(page_title="Tweet Sentiment Analyzer", page_icon="💬", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)

# Colour and emoji per sentiment, used by the badge, bar and chart
SENTIMENT_STYLE = {
    "Positive": {"color": "#22c55e", "emoji": "😊"},
    "Neutral": {"color": "#94a3b8", "emoji": "😐"},
    "Negative": {"color": "#f43f5e", "emoji": "😠"},
}
CLASS_ORDER = ["Negative", "Neutral", "Positive"]
LOW_CONFIDENCE = 0.60

# Shown in the sidebar; accuracy measured on Corona_NLP_test.csv (3,798 tweets, 3 classes)
MODEL_INFO = {
    "RNN": {"acc": "40.7%", "desc": "SimpleRNN on cleaned text. Currently predicts the same class for every tweet."},
    "LSTM": {"acc": "81.7%", "desc": "Bidirectional LSTM on cleaned, tokenized and padded text."},
    "BERT": {"acc": "87.0%", "desc": "Fine-tuned DistilBERT on raw text with its own tokenizer."},
}

SAMPLE_TWEETS = {
    "😊 Grateful": "Huge thanks to all the nurses and doctors working day and night. You are true heroes! #COVID19",
    "😠 Panic buying": "Supermarket shelves are empty again, people are panic buying and prices keep rising. Ridiculous.",
    "😐 News": "The government will announce new lockdown measures for grocery stores tomorrow at 5pm.",
}


def set_tweet(text: str) -> None:
    st.session_state["tweet"] = text


def start_prediction() -> None:
    """Predict button callback: runs before the rerun, so the button can redraw as busy."""
    text = st.session_state.get("tweet", "")
    if text.strip():
        # Snapshot the inputs; the prediction runs on the next rerun
        st.session_state["predicting"] = {"text": text, "model": st.session_state["model"]}
    else:
        st.session_state["empty_warning"] = True


# ---- Sidebar ---------------------------------------------------------------
def render_sidebar(selected: str) -> None:
    with st.sidebar:
        st.markdown("### 🧠 Models")
        for name in AVAILABLE_MODELS:
            info = MODEL_INFO[name]
            active = " active" if name == selected else ""
            st.markdown(
                f"""<div class="model-card{active}">
                    <span class="name">{name}</span><span class="acc">{info['acc']}</span>
                    <div class="desc">{info['desc']}</div></div>""",
                unsafe_allow_html=True,
            )
        st.caption("Accuracy on the Corona NLP test set (3,798 tweets).")

        st.markdown("### ⚙️ Pipeline")
        st.markdown(
            "**RNN / LSTM**  \nText → cleaning → Keras tokenizer → padding (100) → model\n\n"
            "**BERT**  \nText → BERT tokenizer → DistilBERT → softmax"
        )


# ---- Result ----------------------------------------------------------------
def render_result(result: dict) -> None:
    """Show the predicted sentiment, its confidence and the class distribution."""
    label, confidence = result["label"], result["confidence"]
    color = SENTIMENT_STYLE[label]["color"]
    emoji = SENTIMENT_STYLE[label]["emoji"]

    with st.container(border=True):
        left, right = st.columns(2, gap="large")

        with left:
            st.markdown('<div class="section-label">Predicted sentiment</div>', unsafe_allow_html=True)
            st.markdown(
                f"""<div class="sentiment-badge" style="background:{color}1f;border:1px solid {color};color:{color};">
                    {emoji} {label}</div>
                    <div class="muted">Model: {result['model']}</div>""",
                unsafe_allow_html=True,
            )

        with right:
            warning = (
                '<div class="muted">⚠️ Low confidence: the model is unsure about this tweet.</div>'
                if confidence < LOW_CONFIDENCE
                else ""
            )
            st.markdown(
                f"""<div class="section-label">Confidence</div>
                    <div class="confidence-value" style="color:{color};">{confidence:.1%}</div>
                    <div class="bar-track"><div class="bar-fill"
                        style="width:{confidence * 100:.1f}%;background:{color};"></div></div>
                    {warning}""",
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown('<div class="section-label">Class distribution</div>', unsafe_allow_html=True)
        df = pd.DataFrame(
            {"Sentiment": list(result["distribution"]), "Probability": list(result["distribution"].values())}
        )
        bars = (
            alt.Chart(df)
            .mark_bar(cornerRadiusEnd=8, height=28)
            .encode(
                x=alt.X(
                    "Probability:Q",
                    scale=alt.Scale(domain=[0, 1.12]),  # room for the % labels
                    axis=None,
                ),
                y=alt.Y(
                    "Sentiment:N",
                    sort=CLASS_ORDER,
                    title=None,
                    axis=alt.Axis(labelFontSize=13, labelColor="#cbd5e1", domain=False, ticks=False, labelPadding=8),
                ),
                color=alt.Color(
                    "Sentiment:N",
                    scale=alt.Scale(domain=CLASS_ORDER, range=[SENTIMENT_STYLE[s]["color"] for s in CLASS_ORDER]),
                    legend=None,
                ),
                tooltip=["Sentiment", alt.Tooltip("Probability:Q", format=".1%")],
            )
        )
        text = bars.mark_text(align="left", dx=8, fontSize=13, fontWeight="bold").encode(
            text=alt.Text("Probability:Q", format=".1%"), color=alt.value("#e2e8f0")
        )
        chart = (
            (bars + text)
            .properties(height=150, background="transparent")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart, width="stretch")

    if result.get("cleaned_text") is not None:
        with st.expander("🔍 Preprocessed text (what the model read)"):
            st.code(result["cleaned_text"] or "(empty after cleaning)", language=None)


# ---- Page --------------------------------------------------------------------
st.markdown(
    """<div class="hero">
        <span class="hero-badge">NLP · SENTIMENT ANALYSIS</span>
        <h1>Tweet Sentiment Analyzer</h1>
        <p>Find out if a tweet is Positive, Negative or Neutral using RNN, LSTM or BERT.</p>
    </div>""",
    unsafe_allow_html=True,
)

# Set by start_prediction(): {"text", "model"} while a prediction is pending, else None
predicting = st.session_state.get("predicting")

with st.container(border=True):
    st.text_area(
        "Tweet text",
        key="tweet",
        placeholder="Type or paste a tweet here...",
        height=130,
        max_chars=1000,
    )

    st.caption("Or try a sample:")
    chip_cols = st.columns(len(SAMPLE_TWEETS))
    for col, (title, text) in zip(chip_cols, SAMPLE_TWEETS.items()):
        col.button(title, on_click=set_tweet, args=(text,), width="stretch")

    model_name = st.selectbox("Model", AVAILABLE_MODELS, index=AVAILABLE_MODELS.index("LSTM"), key="model")
    # Busy state: disabled button with a spinner (CSS in styles.py), so it can't be clicked twice
    st.button(
        f"Analyzing with {predicting['model']}..." if predicting else "✨ Predict sentiment",
        key="predict",
        type="primary",
        width="stretch",
        on_click=start_prediction,
        disabled=bool(predicting),
    )

render_sidebar(model_name)

# ---- Prediction ------------------------------------------------------------
# The button is already drawn in its busy state at this point; run the model,
# then rerun so the button comes back enabled with the new result.
if predicting:
    try:
        load_model(predicting["model"])  # cached after the first time
        st.session_state["result"] = predict(predicting["text"], predicting["model"])
        st.session_state.pop("error", None)
    except Exception as e:  # show errors in the app instead of a stack trace
        st.session_state.pop("result", None)
        st.session_state["error"] = f"Prediction failed: {e}"
    finally:
        st.session_state["predicting"] = None
    st.rerun()

if st.session_state.pop("empty_warning", False):
    st.warning("Please enter a tweet to analyze.")
if st.session_state.get("error"):
    st.error(st.session_state["error"])

result = st.session_state.get("result")
if result:
    render_result(result)

st.markdown(
    '<div class="footer">Trained on the Coronavirus tweets NLP dataset · Built with Streamlit</div>',
    unsafe_allow_html=True,
)
