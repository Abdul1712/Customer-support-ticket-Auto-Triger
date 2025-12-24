from fastapi import FastAPI
import joblib
import os
import re
import string

app = FastAPI(title="Customer Support Ticket Auto-Triage API")

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.strip()

MODEL_PATH = "model.joblib"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "model.joblib not found. Please run main.py first to train and save the model."
    )

model = joblib.load(MODEL_PATH)

@app.post("/predict")
def predict(subject: str, description: str):
    text = clean_text(subject + " " + description)
    category = model.predict([text])[0]
    return {"predicted_category": category}
