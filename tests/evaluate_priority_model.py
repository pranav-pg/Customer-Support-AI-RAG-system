
"""Evaluate the trained ticket priority classification model."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
# from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedShuffleSplit
# Import compatibility helper before loading the saved pipeline.
from src.ml.priority import to_dense_transform  # noqa: F401


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / r"C:\Customer Support\data\raw\customer_support_tickets.csv"
MODEL_PATH = BASE_DIR / r"C:\Customer Support\models\ticket_priority_model.pkl"

PRIORITY_LABELS = ["Low", "Medium", "High", "Critical"]

FEATURE_COLUMNS = [
    "ticket_description",
    "ticket_subject",
    "ticket_channel",
    "ticket_type",
]


def main():
    """Load data, evaluate the model, and print metrics."""

    df = pd.read_csv(DATA_PATH)

    df.columns = (
        df.columns.str.lower()
        .str.replace(" ", "_", regex=False)
    )

    df = df[FEATURE_COLUMNS + ["ticket_priority"]].copy()

    df["ticket_priority"] = pd.Categorical(
        df["ticket_priority"],
        categories=PRIORITY_LABELS,
        ordered=True,
    ).codes

    if (df["ticket_priority"] < 0).any():
        raise ValueError("Dataset contains unknown priority labels.")

    X = df[FEATURE_COLUMNS]
    y = df["ticket_priority"]

    splitter = StratifiedShuffleSplit(
        n_splits=10,
        test_size=0.2,
        random_state=    42,
    )

    train_indices, test_indices = next(
        splitter.split(X,y)
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    model = joblib.load(MODEL_PATH)

    predictions = model.predict(X_test).astype(int)

    print("\nPriority Model Evaluation")
    print("=" * 45)
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2, 3],
            target_names=PRIORITY_LABELS,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1, 2, 3],
        )
    )


if __name__ == "__main__":
    main()
