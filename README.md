# AI Fake News Detector

A machine-learning NLP prototype that classifies news text as potentially real or fake using TF-IDF features and Logistic Regression.

## Problem

False and misleading information can spread rapidly online. Automatically analyzing news text can help flag potentially suspicious content for further human verification.

## Pipeline

News Text
↓
Text Preprocessing
↓
TF-IDF
↓
Logistic Regression
↓
REAL / FAKE
↓
Confidence Score
↓
Streamlit Dashboard

## Machine Learning

The project uses:

- TF-IDF
- Logistic Regression
- Train/test split
- Accuracy
- Precision
- Recall
- F1-score

## Dashboard

The Streamlit dashboard allows users to enter news text and receive:

- Classification
- Confidence score
- Model explanation/disclaimer

Run:

```bash
streamlit run src/dashboard.py