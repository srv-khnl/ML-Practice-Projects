from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


DATA_PATH = Path(__file__).resolve().parent / "data.txt"


@st.cache_resource(show_spinner="Training the emotion classifier...")
def load_model() -> Pipeline:
    data = pd.read_csv(
        DATA_PATH,
        sep=";",
        header=None,
        names=["text", "emotion"],
        encoding="utf-8",
    )
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(data["text"], data["emotion"])
    return model


st.set_page_config(
    page_title="Emotion Classifier",
    page_icon="💬",
    layout="centered",
)

st.title("Emotion Classifier")
st.write(
    "Enter a sentence to see which emotion the text classifier recognizes."
)

with st.sidebar:
    st.header("About this model")
    st.write("TF-IDF text features with a Logistic Regression classifier.")
    st.caption("The notebook reported 84.13% accuracy on its 20% test split.")
    st.write("Supported emotions")
    st.write("Joy · Sadness · Anger · Fear · Love · Surprise")

with st.form("emotion-classifier"):
    text = st.text_area(
        "Your text",
        placeholder="For example: I feel so happy to see my friends again.",
        max_chars=5000,
        height=150,
    )
    submitted = st.form_submit_button("Classify emotion", type="primary")

if submitted:
    if not text.strip():
        st.warning("Enter some text before classifying.")
    else:
        model = load_model()
        scores = model.predict_proba([text])[0]
        labels = model.classes_
        best_index = scores.argmax()

        st.subheader(f"Predicted emotion: {labels[best_index].title()}")
        st.caption("Class scores are model estimates, not calibrated probabilities.")

        score_table = pd.DataFrame(
            {"Score": scores},
            index=[label.title() for label in labels],
        ).sort_values("Score", ascending=False)
        st.bar_chart(score_table)
