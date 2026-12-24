
"""Test SQLAlchemy model registration and table creation."""

import src.models  # Registers all model classes with Base.

from src.database import Base, engine


def test_models():
    """Create tables and verify that all expected tables exist."""

    Base.metadata.create_all(bind=engine)

    expected_tables = {
        "conversation_messages",
        "customers",
        "agents",
        "tickets",
        "ticket_status_history",
        "customer_interactions",
        "ai_predictions",
    }

    actual_tables = set(Base.metadata.tables.keys())

    missing_tables = expected_tables - actual_tables

    assert not missing_tables, (
        f"Missing database tables: {missing_tables}"
    )

    print("All customer support database models created successfully!")


if __name__ == "__main__":
    test_models()
