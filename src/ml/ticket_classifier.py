
"""
Intelligent ticket automation service.
"""

from src.ml.model_loader import load_ticket_classifier
from src.ml.sentiment_analyzer import predict_sentiment
from src.ml.intent_classifier import predict_intent
from src.ml.priority import predict_ticket_priority
from sqlalchemy import func,case
from sqlalchemy.orm import Session
from src.models import Agent,Ticket


def predict_ticket_category(text: str) -> dict:
    """Predict ticket category and confidence."""

    if not text or not text.strip():
        raise ValueError("Ticket description cannot be empty.")

    saved_data = load_ticket_classifier()

    model = saved_data["model"]
    tfidf = saved_data["tfidf"]

    features = tfidf.transform([text.strip()])

    prediction = model.predict(features)[0]

    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        confidence = float(max(probabilities))

    return {
        "category": str(prediction),
        "confidence": confidence,
        "model_name": saved_data["model_name"],
    }


def analyze_ticket(text: str,subject: str="customer support request") -> dict:
    """Run category, sentiment,priority and intent analysis on a ticket."""

    if not text or not text.strip():
        raise ValueError("Ticket description cannot be empty.")

    category_result = predict_ticket_category(text)
    sentiment_result = predict_sentiment(text)
    intent_result = predict_intent(text)
    priority_result = predict_ticket_priority(
        subject=subject,
        description=text,
        category=category_result["category"],
    )
    return {
        "category": category_result["category"],
        "category_confidence": category_result["confidence"],
        "sentiment": sentiment_result["sentiment"],
        "sentiment_confidence": sentiment_result["confidence"],
        "intent": intent_result["intent"],
        "priority": priority_result["priority"],
        "priority_confidence": priority_result["confidence"],
    }

def recommend_support_team(category: str) -> str | None:
    """Recommend a support team based on ticket category."""

    category_to_team = {
        "Refund request": "Billing",
        "Biling inquiry":"Billing",
        "Cancellation request": "Account Management",
        "Product inquiry": "Product Support",
        "Technical issue": "Technical Support",
    }

    return category_to_team.get(category)

def find_support_agent(team: str, db: Session) -> Agent | None:
    """Find the least-loaded active agent in the specified team."""

    active_statuses = ["open", "in_progress", "pending"]

    return (
        db.query(Agent)
        .outerjoin(Ticket, Ticket.assigned_agent_id == Agent.id)
        .filter(
            Agent.id != 1,
            Agent.team == team,
            Agent.is_active.is_(True),
        )
        .group_by(Agent.id)
        .order_by(
            func.sum(
                case(
                    (Ticket.status.in_(active_statuses), 1),
                    else_=0,
                )
            ).asc(),
            Agent.id.asc(),
        )
        .first()
    )