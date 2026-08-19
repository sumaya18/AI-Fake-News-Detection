import os
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "fake_news_model.pkl"
)

model = joblib.load(MODEL_PATH)

print("=" * 60)
print("AI FAKE NEWS DETECTOR")
print("=" * 60)

while True:

    text = input("\nEnter news text (or type exit): ")

    if text.lower() == "exit":
        break

    prediction = model.predict([text])[0]

    probabilities = model.predict_proba([text])[0]

    confidence = max(probabilities)

    if prediction == 1:
        result = "REAL"
    else:
        result = "FAKE"

    print("\nPrediction :", result)
    print("Confidence :", f"{confidence:.2%}")