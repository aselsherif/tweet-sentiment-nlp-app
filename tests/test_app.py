"""End-to-end check of the Streamlit app for all three models.

Runs app.py headless with Streamlit's AppTest: types a tweet, picks a model,
clicks Predict and checks the rendered result.

Run with:  python -m tests.test_app
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
TIMEOUT = 180  # first BERT/TensorFlow load can be slow on a cold machine

CASES = [
    # (model, tweet, expected label or None to accept any)
    ("LSTM", "Huge thanks to all the nurses and doctors, you are heroes!", "Positive"),
    ("LSTM", "Shelves are empty, people are panic buying and prices keep rising. Terrible.", "Negative"),
    ("BERT", "Huge thanks to all the nurses and doctors, you are heroes!", "Positive"),
    ("BERT", "The government will announce new lockdown measures tomorrow at 5pm.", "Neutral"),
    ("RNN", "Shelves are empty, people are panic buying. Terrible.", None),  # known constant output
]


def page_text(at: AppTest) -> str:
    return " ".join(str(m.value) for m in at.markdown)


def run_case(model: str, tweet: str, expected: str | None) -> bool:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_area(key="tweet").input(tweet)
    at.selectbox[0].select(model)
    predict_btn = next(b for b in at.button if "Predict" in b.label)
    predict_btn.click().run()

    if at.exception or at.error:
        print(f"FAIL {model}: app error -> {[e.value for e in at.exception] + [e.value for e in at.error]}")
        return False

    result = at.session_state["result"]
    text = page_text(at)
    checks = {
        "badge shows label": result["label"] in text,
        "confidence shown": f"{result['confidence']:.1%}" in text,
        "distribution sums to 1": abs(sum(result["distribution"].values()) - 1) < 1e-3,
        "chart rendered": "Class distribution" in text,
        "expected label": expected is None or result["label"] == expected,
    }
    ok = all(checks.values())
    failed = [k for k, v in checks.items() if not v]
    print(
        f"{'PASS' if ok else 'FAIL'} {model:4s} -> {result['label']:8s} {result['confidence']:6.1%}"
        f"{'' if ok else '  failed: ' + ', '.join(failed)}  | {tweet[:50]}"
    )
    return ok


def run_empty_input() -> bool:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    next(b for b in at.button if "Predict" in b.label).click().run()
    ok = any("Please enter a tweet" in w.value for w in at.warning) and "result" not in at.session_state
    print(f"{'PASS' if ok else 'FAIL'} empty input shows a warning")
    return ok


def run_sample_chip() -> bool:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    next(b for b in at.button if "Panic buying" in b.label).click().run()
    ok = "panic buying" in at.text_area(key="tweet").value
    print(f"{'PASS' if ok else 'FAIL'} sample chip fills the text box")
    return ok


if __name__ == "__main__":
    results = [run_empty_input(), run_sample_chip()]
    results += [run_case(*case) for case in CASES]
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)
