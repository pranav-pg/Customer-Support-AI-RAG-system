
"""Load trained machine learning models."""

from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"

_classifier_data = None


def load_ticket_classifier():
    """Load the existing ticket classification model."""

    global _classifier_data

    if _classifier_data is None:
        model_path = MODEL_DIR / "best_ticket_classifier.pkl"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Ticket classifier not found: {model_path}"
            )

        _classifier_data = joblib.load(model_path)

    return _classifier_data
