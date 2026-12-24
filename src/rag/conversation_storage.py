
"""
Persistent storage for conversation messages.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.models import ConversationMessage
from src.rag.conversation import ChatMessage


class ConversationStorage:
    """Manage persistent conversation history using SQLite."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
    ) -> None:
        """Save a conversation message to the database."""

        if not conversation_id or not conversation_id.strip():
            raise ValueError("Conversation ID cannot be empty.")

        if role not in ("user", "assistant"):
            raise ValueError("Role must be user or assistant.")

        if not content or not content.strip():
            raise ValueError("Message content cannot be empty.")

        message = ConversationMessage(
            conversation_id=conversation_id,
            role=role,
            content=content,
        )

        try:
            self.db.add(message)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    def get_history(self, conversation_id: str) -> list[ChatMessage]:
        """Retrieve conversation history in chronological order."""

        statement = (
            select(ConversationMessage)
            .where(
                ConversationMessage.conversation_id == conversation_id
            )
            .order_by(ConversationMessage.id.asc())
        )

        messages = self.db.scalars(statement).all()

        return [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in messages
        ]

    def clear_history(self, conversation_id: str) -> None:
        """Delete all messages belonging to a conversation."""

        try:
            statement = select(ConversationMessage).where(
                ConversationMessage.conversation_id == conversation_id
            )

            messages = self.db.scalars(statement).all()

            for message in messages:
                self.db.delete(message)

            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
