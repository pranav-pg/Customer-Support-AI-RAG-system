
from src.database import Base, DATABASE_URL, engine

def test_database_connection():
    """Verify that the SQLite database connection works."""
    with engine.connect() as connection:
        assert connection is not None

    assert DATABASE_URL.startswith("sqlite:///")


if __name__ == "__main__":
    test_database_connection()
    print("Database connection test passed!")
