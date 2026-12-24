"""
Intent classification module for customer support tickets.

Loads the trained SVM model, TF-IDF vectorizer, and label encoder
to identify the intent behind a customer's message.
"""

from pathlib import Path

import joblib

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models" / "intent_svm"

model = None
vectorizer = None
label_encoder = None


def load_intent_model():
    """
    Load the trained intent classification components once.

    Returns:
        tuple: SVM model, TF-IDF vectorizer, and label encoder.
    """
    global model, vectorizer, label_encoder

    if model is None:
        model = joblib.load(MODEL_DIR / "svm_model.pkl")
        vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
        label_encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")

    return model, vectorizer, label_encoder


def predict_intent(text: str) -> dict:
    """
    Predict the intent of a customer support message.

    Args:
        text: Customer message or ticket description.

    Returns:
        dict: Predicted intent.
    """
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    model, vectorizer, label_encoder = load_intent_model()

    features = vectorizer.transform([text.strip()])
    prediction = model.predict(features)

    intent = label_encoder.inverse_transform(prediction)[0]

    return {
        "intent": str(intent),
    }