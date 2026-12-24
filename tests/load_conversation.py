
"""Retrieve a conversation after a Python process restart."""

from src.database import SessionLocal
from src.rag.conversation_storage import ConversationStorage

CONVERSATION_ID = "restart_test_001"


def load_conversation():
    """Load previously saved conversation messages."""

    with SessionLocal() as db:
        storage = ConversationStorage(db)

        history = storage.get_history(CONVERSATION_ID)

        assert len(history) == 2

        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

        print("\nRetrieved conversation:")
        for message in history:
            print(f"{message['role']}: {message['content']}")

        print("\nProcess restart persistence test passed!")

        storage.clear_history(CONVERSATION_ID)


if __name__ == "__main__":
    load_conversation()
