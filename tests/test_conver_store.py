
from src.database import SessionLocal
from src.rag.conversation_storage import ConversationStorage


def test_conversation_storage():
    """Test saving, retrieving, and deleting conversation history."""

    conversation_id = "test_conversation_001"

    with SessionLocal() as db:
        storage = ConversationStorage(db)

        # Remove old test data.
        storage.clear_history(conversation_id)

        # Save messages.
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

        # Retrieve messages.
        history = storage.get_history(conversation_id)

        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

        print("Retrieved conversation history:")
        print(history)

        # Delete test data.
        storage.clear_history(conversation_id)

        assert storage.get_history(conversation_id) == []

    print("Persistent conversation storage test passed!")


if __name__ == "__main__":
    test_conversation_storage()
