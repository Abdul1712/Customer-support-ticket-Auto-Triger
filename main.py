
# Customer Support Ticket Auto-Triage System
# Python 3.8+

import pandas as pd
import re
import string
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    required_columns = {"Subject", "Description", "Category"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns: {required_columns}")
    df["text"] = (df["Subject"] + " " + df["Description"]).apply(clean_text)
    return df

def train_model(df: pd.DataFrame):
    X = df["text"]
    y = df["Category"]

    num_classes = y.nunique()
    num_samples = len(df)

    # If dataset is too small, skip test split
    if num_samples < num_classes * 2:
        print("⚠ Dataset too small for train/test split.")
        print("Training on full dataset without evaluation.")

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2)
            )),
            ("classifier", LogisticRegression(
                max_iter=1000
            ))
        ])

        pipeline.fit(X, y)
        return pipeline

    # Calculate safe test size
    test_size = max(num_classes, int(0.2 * num_samples))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y if y.value_counts().min() >= 2 else None
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )),
        ("classifier", LogisticRegression(
            max_iter=1000
        ))
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    return pipeline


def predict_ticket_category(model, subject: str, description: str) -> str:
    text = clean_text(subject + " " + description)
    return model.predict([text])[0]

if __name__ == "__main__":
    df = load_data("tickets.csv")

    model = train_model(df)

# Save trained model
joblib.dump(model, "model.joblib")
print("✅ Model saved as model.joblib")

# Sample prediction
result = predict_ticket_category(
    model,
    "Unable to login",
    "I forgot my password and cannot access my account"
)
print("Predicted Category:", result)

