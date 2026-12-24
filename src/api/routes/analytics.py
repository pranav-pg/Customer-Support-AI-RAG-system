
"""Analytics endpoints for the customer support dashboard."""

from collections import Counter, defaultdict
from datetime import date

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from src.database import get_db
from src.models import Ticket, Agent, AIPrediction

router = APIRouter(prefix="/analytics", tags=["Analytics"])


def count_values(values):
    """Count values and return a JSON-friendly dictionary."""
    return dict(Counter(
        str(value) if value else "Unknown"
        for value in values
    ))


@router.get("/summary")
def get_analytics_summary(db: Session = Depends(get_db)):
    """Return ticket, sentiment, and agent analytics."""

    tickets = db.query(Ticket).all()
    agents = db.query(Agent).all()

    total = len(tickets)

    statuses = [
        (ticket.status or "Unknown").lower()
        for ticket in tickets
    ]

    priorities = [
        ticket.priority or "Unknown"
        for ticket in tickets
    ]

    categories = [
        ticket.category or "Uncategorized"
        for ticket in tickets
    ]

    resolved_statuses = {"resolved", "closed"}

    resolved = sum(
        status in resolved_statuses for status in statuses
    )

    open_count = sum(status == "open" for status in statuses)
    in_progress = sum(status == "in_progress" for status in statuses)
    pending = sum(status == "pending" for status in statuses)

    critical = sum(
        str(ticket.priority or "").lower() == "critical"
        for ticket in tickets
    )

    # Ticket creation trends
    daily_trends = Counter()

    for ticket in tickets:
        if ticket.created_at:
            day = ticket.created_at.date().isoformat()
            daily_trends[day] += 1

    # Latest sentiment prediction per ticket
    predictions = (
        db.query(AIPrediction)
        .filter(AIPrediction.prediction_type == "sentiment")
        .order_by(
            AIPrediction.created_at.desc(),
            AIPrediction.id.desc(),
        )
        .all()
    )

    latest_sentiment = {}

    for prediction in predictions:
        if prediction.ticket_id not in latest_sentiment:
            latest_sentiment[prediction.ticket_id] = (
                prediction.predicted_value
            )

    sentiment_distribution = count_values(
        latest_sentiment.values()
    )

    # Agent workload and resolved tickets
    agent_stats = defaultdict(
        lambda: {"assigned_tickets": 0, "resolved_tickets": 0}
    )

    for ticket in tickets:
        if ticket.assigned_agent_id is not None:
            agent_id = ticket.assigned_agent_id

            agent_stats[agent_id]["assigned_tickets"] += 1

            if (ticket.status or "").lower() in resolved_statuses:
                agent_stats[agent_id]["resolved_tickets"] += 1

    agent_performance = []

    for agent in agents:
        stats = agent_stats[agent.id]

        agent_performance.append({
            "agent_id": agent.id,
            "agent_name": agent.name,
            "team": agent.team,
            "is_active": agent.is_active,
            "assigned_tickets": stats["assigned_tickets"],
            "resolved_tickets": stats["resolved_tickets"],
        })

    unassigned = sum(
        ticket.assigned_agent_id is None for ticket in tickets
    )

    return {
        "total_tickets": total,
        "open_tickets": open_count,
        "in_progress_tickets": in_progress,
        "pending_tickets": pending,
        "resolved_tickets": resolved,
        "critical_tickets": critical,
        "unassigned_tickets": unassigned,
        "resolution_rate": round(
            resolved / total * 100, 2
        ) if total else 0,
        "status_distribution": count_values(statuses),
        "priority_distribution": count_values(priorities),
        "category_distribution": count_values(categories),
        "sentiment_distribution": sentiment_distribution,
        "agent_performance": agent_performance,
        "daily_trends": dict(sorted(daily_trends.items())),
    }
