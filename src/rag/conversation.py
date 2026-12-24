
"""
Manage conversation history for the RAG system.
"""

from typing import TypedDict


class ChatMessage(TypedDict):
    role: str
    content: str


class ConversationMemory:
    """Maintain message history for individual conversations."""

    def __init__(self, max_messages: int = 10) -> None:
        if max_messages < 1:
            raise ValueError("max_messages must be at least 1.")

        self.max_messages = max_messages
        self.conversations: dict[str, list[ChatMessage]] = {}

    def add_message(self,conversation_id: str,role: str,content: str) -> None:
        """Add a message to a conversation."""

        if not conversation_id.strip():
            raise ValueError("Conversation ID cannot be empty.")

        if role not in ("user", "assistant"):
            raise ValueError("Role must be user or assistant.")

        if not content.strip():
            raise ValueError("Message content cannot be empty.")

        history = self.conversations.setdefault(
            conversation_id, []
        )

        history.append({
            "role": role,
            "content": content
        })

        self.conversations[conversation_id] = (
            history[-self.max_messages:]
        )

    def get_history(self,conversation_id: str) -> list[ChatMessage]:
        """Return conversation history."""

        return self.conversations.get(
            conversation_id, []
        ).copy()

    def clear_history(self, conversation_id: str) -> None:
        """Clear a conversation's history."""
        self.conversations.pop(conversation_id, None)
