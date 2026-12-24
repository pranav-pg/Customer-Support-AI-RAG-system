
"""
SQLAlchemy models for the customer support ticket management system.
"""
from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from src.database import Base


def utc_now() -> datetime:
    """Return the current UTC date and time."""
    return datetime.now(timezone.utc)


class ConversationMessage(Base):
    """Store individual messages belonging to RAG conversations."""

    __tablename__ = "conversation_messages"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    conversation_id: Mapped[str] = mapped_column(
        String(255), index=True, nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class Customer(Base):
    """Store customer information."""

    __tablename__ = "customers"

    id: Mapped[int] = mapped_column( Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    phone: Mapped[str | None] = mapped_column(String(30), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    tickets: Mapped[list["Ticket"]] = relationship(back_populates="customer")
    interactions: Mapped[list["CustomerInteraction"]] = relationship(back_populates="customer")
    password_hash: Mapped[str | None] = mapped_column(String(255),nullable=True,)

class Agent(Base):
    """Store customer support agent information."""

    __tablename__ = "agents"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )
    password_hash: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )
    team: Mapped[str | None] = mapped_column(String(100), nullable=True)
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    assigned_tickets: Mapped[list["Ticket"]] = relationship(
        back_populates="assigned_agent",
        foreign_keys="Ticket.assigned_agent_id",
    )
    status_changes: Mapped[list["TicketStatusHistory"]] = relationship(
        back_populates="changed_by_agent"
    )
    interactions: Mapped[list["CustomerInteraction"]] = relationship(
        back_populates="agent"
    )

class Ticket(Base):
    """Store customer support ticket information."""

    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), nullable=False, index=True)
    assigned_agent_id: Mapped[int | None] = mapped_column(ForeignKey("agents.id"), nullable=True, index=True)
    subject: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str | None] = mapped_column(String(100), nullable=True)
    priority: Mapped[str | None] = mapped_column(String(30), nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="open", nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True),default=utc_now,onupdate=utc_now,nullable=False,)

    customer: Mapped["Customer"] = relationship(back_populates="tickets")
    assigned_agent: Mapped["Agent | None"] = relationship(
        back_populates="assigned_tickets",
        foreign_keys=[assigned_agent_id],
    )
    status_history: Mapped[list["TicketStatusHistory"]] = relationship(
        back_populates="ticket",
        cascade="all, delete-orphan",
    )
    interactions: Mapped[list["CustomerInteraction"]] = relationship(
        back_populates="ticket",
        cascade="all, delete-orphan",
    )
    ai_predictions: Mapped[list["AIPrediction"]] = relationship(
        back_populates="ticket",
        cascade="all, delete-orphan",
    )


class TicketStatusHistory(Base):
    """Record changes to ticket status."""

    __tablename__ = "ticket_status_history"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    ticket_id: Mapped[int] = mapped_column(
        ForeignKey("tickets.id"), nullable=False, index=True
    )
    old_status: Mapped[str | None] = mapped_column(
        String(30), nullable=True
    )
    new_status: Mapped[str] = mapped_column(
        String(30), nullable=False
    )
    changed_by_agent_id: Mapped[int | None] = mapped_column(
        ForeignKey("agents.id"), nullable=True
    )
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    ticket: Mapped["Ticket"] = relationship(
        back_populates="status_history"
    )
    changed_by_agent: Mapped["Agent | None"] = relationship(
        back_populates="status_changes"
    )


class CustomerInteraction(Base):
    """Store messages and interactions associated with a ticket."""

    __tablename__ = "customer_interactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id"), nullable=False, index=True)
    customer_id: Mapped[int | None] = mapped_column(ForeignKey("customers.id"), nullable=True)
    agent_id: Mapped[int | None] = mapped_column(ForeignKey("agents.id"), nullable=True)
    sender_type: Mapped[str] = mapped_column(String(30), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    ticket: Mapped["Ticket"] = relationship(back_populates="interactions")
    customer: Mapped["Customer | None"] = relationship(back_populates="interactions")
    agent: Mapped["Agent | None"] = relationship(back_populates="interactions")


class AIPrediction(Base):
    """Store AI-generated ticket predictions."""

    __tablename__ = "ai_predictions"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    ticket_id: Mapped[int] = mapped_column(
        ForeignKey("tickets.id"), nullable=False, index=True
    )
    prediction_type: Mapped[str] = mapped_column(
        String(50), nullable=False
    )
    predicted_value: Mapped[str] = mapped_column(
        String(255), nullable=False
    )
    confidence: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    model_name: Mapped[str | None] = mapped_column(
        String(150), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    ticket: Mapped["Ticket"] = relationship(
        back_populates="ai_predictions"
    )
