import pandas as pd
import streamlit as st
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

st.set_page_config(page_title="Newsgroup Classifier", layout="centered")

CATEGORIES = [
    "rec.sport.baseball",
    "sci.med",
    "comp.graphics",
    "talk.politics.misc",
]


@st.cache_resource(show_spinner="Training models, this takes a moment...")
def build_models():
    train = fetch_20newsgroups(
        subset="train",
        categories=CATEGORIES,
        remove=("headers", "footers", "quotes"),
    )

    count_model = make_pipeline(
        CountVectorizer(stop_words="english"),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    tfidf_model = make_pipeline(
        TfidfVectorizer(stop_words="english"),
        LogisticRegression(max_iter=1000, random_state=42),
    )

    count_model.fit(train.data, train.target)
    tfidf_model.fit(train.data, train.target)

    return count_model, tfidf_model, train.target_names


count_model, tfidf_model, target_names = build_models()

st.title("Newsgroup classifier")
st.write(
    "Classifies text into one of four newsgroups. Both models use the same "
    "classifier, so any difference comes from how the text is turned into features."
)

mode = st.radio(
    "Feature representation",
    ["CountVectorizer", "TfidfVectorizer", "Both"],
    horizontal=True,
)

text = st.text_area("Text to classify", height=200)

examples = {
    "Baseball": "The pitcher threw a fastball in the ninth inning and the runner stole second base.",
    "Medicine": "The patient was prescribed a lower dosage after the blood test came back abnormal.",
    "Graphics": "I am trying to render a polygon mesh with OpenGL but the texture mapping looks wrong.",
    "Out of domain": "Hayabusa model is a good model for bikes. It has nitrogen gas in it.",
}

with st.expander("Example inputs"):
    for label, sentence in examples.items():
        st.caption(f"**{label}** - {sentence}")


def show_result(name, model, text):
    pred = model.predict([text])[0]
    proba = model.predict_proba([text])[0]

    st.subheader(name)
    st.metric(target_names[pred], f"{proba[pred]:.1%}")

    df = pd.DataFrame({"category": target_names, "probability": proba})
    df = df.sort_values("probability", ascending=False).set_index("category")
    st.bar_chart(df)


if st.button("Classify", type="primary"):
    if not text.strip():
        st.warning("Enter some text first.")
    else:
        if mode == "CountVectorizer":
            show_result("CountVectorizer", count_model, text)
        elif mode == "TfidfVectorizer":
            show_result("TfidfVectorizer", tfidf_model, text)
        else:
            left, right = st.columns(2)
            with left:
                show_result("CountVectorizer", count_model, text)
            with right:
                show_result("TfidfVectorizer", tfidf_model, text)

            c_pred = count_model.predict([text])[0]
            t_pred = tfidf_model.predict([text])[0]
            if c_pred == t_pred:
                st.info(f"Both models agree: {target_names[c_pred]}")
            else:
                st.warning(
                    f"Models disagree - CountVectorizer says {target_names[c_pred]}, "
                    f"TfidfVectorizer says {target_names[t_pred]}"
                )
