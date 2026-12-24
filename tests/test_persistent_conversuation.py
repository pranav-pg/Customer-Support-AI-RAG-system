
"""
Test that conversation history persists across service instances.
"""

from src.database import SessionLocal
from src.rag.conversation_storage import ConversationStorage


def test_persistent_conversation():
    """Verify conversation history survives new database sessions."""

    conversation_id = "persistence_test_001"

    # Step 1: Save conversation using the first database session.
    with SessionLocal() as db:
        storage = ConversationStorage(db)

        storage.clear_history(conversation_id)

        storage.add_message(
            conversation_id,
            "user",
            "How can I request a refund?",
        )

        storage.add_message(
            conversation_id,
            "assistant",
            "You can request a refund through the Orders section.",
        )

        print("Conversation saved successfully.")

    # Step 2: Open a completely new database session.
    with SessionLocal() as db:
        storage = ConversationStorage(db)

        history = storage.get_history(conversation_id)

        assert len(history) == 2

        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

        assert history[0]["content"] == (
            "How can I request a refund?"
        )

        print("\nRetrieved conversation from a new session:")
        print(history)

    # Step 3: Clean up test data.
    with SessionLocal() as db:
        storage = ConversationStorage(db)
        storage.clear_history(conversation_id)

    print("\nPersistent conversation test passed!")


if __name__ == "__main__":
    test_persistent_conversation()
