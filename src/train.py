import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "news.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "fake_news_model.pkl")
RESULT_PATH = os.path.join(BASE_DIR, "results", "evaluation.txt")

os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)

data = {
    "text": [
        "Government announces new economic policy to support small businesses",
        "Scientists publish new research on climate change",
        "Company reports strong quarterly revenue growth",
        "Central bank announces changes to interest rates",
        "Researchers develop promising new medical technology",
        "Major university launches new artificial intelligence program",
        "New infrastructure project approved by government",
        "Technology company releases a new software platform",
        "Scientists discover new species during research expedition",
        "Hospital announces expansion of emergency services",

        "SHOCKING secret cure doctors do not want you to know",
        "Government hiding aliens under a secret underground city",
        "Celebrity claims drinking water makes people live forever",
        "Scientists prove the moon is actually made of cheese",
        "Secret website reveals banks will give everyone free money",
        "Doctors shocked by miracle pill that cures every disease",
        "Breaking news: humans can now live without sleep",
        "Government secretly replacing citizens with robots",
        "Famous actor reveals unbelievable secret to immortality",
        "Scientists confirm eating one food makes you lose 50 kilograms",
    ],
    "label": [
        1, 1, 1, 1, 1,
        1, 1, 1, 1, 1,
        0, 0, 0, 0, 0,
        0, 0, 0, 0, 0
    ]
}

df = pd.DataFrame(data)

df.to_csv(DATA_PATH, index=False)

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.25,
    random_state=42,
    stratify=df["label"]
)

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

report = classification_report(
    y_test,
    predictions,
    zero_division=0
)

print("=" * 60)
print("AI FAKE NEWS DETECTOR")
print("=" * 60)

print(f"\nAccuracy: {accuracy:.2%}")

print("\nClassification Report:")
print(report)

joblib.dump(model, MODEL_PATH)

with open(RESULT_PATH, "w") as f:
    f.write(f"Accuracy: {accuracy:.2%}\n\n")
    f.write(report)

print("\nModel saved:")
print(MODEL_PATH)

print("\nDataset saved:")
print(DATA_PATH)

print("\nTRAINING COMPLETE!")