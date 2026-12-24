"""Compatibility helper for loading the saved priority model."""

import sys
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd

def to_dense_transform(x):
    """Convert sparse input into a dense array when required."""
    return x.toarray() if hasattr(x, "toarray") else x


sys.modules["__main__"].to_dense_transform = to_dense_transform

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "ticket_priority_model.pkl"

PRIORITY_LABELS = {
    0: "Low",
    1: "Medium",
    2: "High",
    3: "Critical",
}


@lru_cache(maxsize=1)
def load_priority_model():
    """Load the trained priority classification pipeline."""
    return joblib.load(MODEL_PATH)


def predict_ticket_priority(
    subject: str,
    description: str,
    category: str,
    channel: str = "Email",
) -> dict:
    """Predict ticket priority using the trained pipeline."""

    if not subject.strip() or not description.strip():
        raise ValueError("Ticket subject and description cannot be empty.")

    category_mapping = {
        "Billing inquiry": "Billing inquiry",
        "Cancellation request": "Cancellation request",
        "Product inquiry": "Product inquiry",
        "Technical issue": "Technical issue",
        "Refund request": "Refund request",
    }

    ticket_type = category_mapping.get(category, "Product inquiry")

    input_data = pd.DataFrame([{
        "ticket_description": description,
        "ticket_subject": subject,
        "ticket_channel": channel,
        "ticket_type": ticket_type,
    }])

    model = load_priority_model()
    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]
    confidence = float(max(probabilities))

    return {
        "priority": PRIORITY_LABELS[prediction],
        "confidence": confidence,
        "model_name": "SVM Priority Classifier",
    }