from pathlib import Path
from transformers import pipeline

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "distilbert_sentiment_final"

sentiment_pipeline = None


def load_sentiment_model():
    global sentiment_pipeline

    if sentiment_pipeline is None:
        sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model=str(MODEL_PATH),
            tokenizer=str(MODEL_PATH),
        )

    return sentiment_pipeline


def predict_sentiment(text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    analyzer = load_sentiment_model()
    result = analyzer(text.strip())[0]

    return {
        "sentiment": result["label"],
        "confidence": float(result["score"]),
    }