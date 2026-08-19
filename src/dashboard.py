import os
import joblib
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "fake_news_model.pkl"
)

model = joblib.load(MODEL_PATH)

st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="📰",
    layout="centered"
)

st.title("📰 AI Fake News Detector")

st.write(
    "Enter a news headline or article and the model "
    "will classify it as REAL or FAKE."
)

text = st.text_area(
    "News Text",
    placeholder="Enter a news headline or article..."
)

if st.button("Analyze News"):

    if not text.strip():

        st.warning("Please enter some news text.")

    else:

        prediction = model.predict([text])[0]

        probabilities = model.predict_proba([text])[0]

        confidence = max(probabilities)

        if prediction == 1:
            result = "REAL"
        else:
            result = "FAKE"

        st.subheader("Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Prediction", result)

        with col2:
            st.metric(
                "Confidence",
                f"{confidence:.1%}"
            )

        if result == "REAL":
            st.success("The model classified this news as REAL.")
        else:
            st.error("The model classified this news as FAKE.")

        st.info(
            "This is an educational machine-learning prototype. "
            "The prediction should not be treated as proof that a news "
            "article is true or false."
        )