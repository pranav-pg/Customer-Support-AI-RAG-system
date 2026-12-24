
"""Save a conversation to SQLite and exit."""

from src.database import SessionLocal
from src.rag.conversation_storage import ConversationStorage

CONVERSATION_ID = "restart_test_001"


def save_conversation():
    """Save test messages into persistent storage."""

    with SessionLocal() as db:
        storage = ConversationStorage(db)

        storage.clear_history(CONVERSATION_ID)

        storage.add_message(
            CONVERSATION_ID,
            "user",
            "How can I request a refund?",
        )

        storage.add_message(
            CONVERSATION_ID,
            "assistant",
            "You can request a refund through the Orders section.",
        )

    print("Conversation saved successfully.")


if __name__ == "__main__":
    save_conversation()
