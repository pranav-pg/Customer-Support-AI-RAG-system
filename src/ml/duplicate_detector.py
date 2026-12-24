
"""Detect duplicate and similar customer support tickets."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy.orm import Session
from src.models import Ticket


def find_similar_tickets(subject: str,description: str,db: Session,exclude_ticket_id: int | None = None,threshold: float = 0.70,limit: int = 5,) -> list[dict]:
    """Find existing tickets similar to the supplied ticket."""

    if not subject.strip() and not description.strip():
        raise ValueError("Subject and description cannot both be empty.")

    query_text = f"{subject.strip()} {description.strip()}"

    query = db.query(Ticket)

    if exclude_ticket_id is not None:
        query = query.filter(Ticket.id != exclude_ticket_id)

    tickets = query.all()

    if not tickets:
        return []

    documents = [
        f"{ticket.subject} {ticket.description}"
        for ticket in tickets
    ]

    vectorizer = TfidfVectorizer(stop_words="english")

    try:
        document_vectors = vectorizer.fit_transform(
            documents + [query_text]
        )
    except ValueError:
        return []

    similarities = cosine_similarity(
        document_vectors[-1],
        document_vectors[:-1],
    )[0]

    matches = []

    for ticket, score in zip(tickets, similarities):
        if score >= threshold:
            matches.append({
                "ticket_id": ticket.id,
                "subject": ticket.subject,
                "status": ticket.status,
                "similarity": round(float(score), 4),
            })

    matches.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    return matches[:limit]

def find_similar_resolved_tickets(
    subject: str,
    description: str,
    db: Session,
    exclude_ticket_id: int | None = None,
    threshold: float = 0.50,
    limit: int = 5,
) -> list[dict]:
    """Find similar previously resolved tickets."""

    if not subject.strip() and not description.strip():
        raise ValueError("Subject and description cannot both be empty.")

    query = db.query(Ticket).filter(Ticket.status == "resolved")

    if exclude_ticket_id is not None:
        query = query.filter(Ticket.id != exclude_ticket_id)

    tickets = query.all()

    if not tickets:
        return []

    query_text = f"{subject.strip()} {description.strip()}"
    documents = [
        f"{ticket.subject} {ticket.description}"
        for ticket in tickets
    ]

    vectorizer = TfidfVectorizer(stop_words="english")

    try:
        vectors = vectorizer.fit_transform(documents + [query_text])
    except ValueError:
        return []

    scores = cosine_similarity(vectors[-1], vectors[:-1])[0]

    matches = []

    for ticket, score in zip(tickets, scores):
        if score >= threshold:
            matches.append({
                "ticket_id": ticket.id,
                "subject": ticket.subject,
                "description": ticket.description,
                "status": ticket.status,
                "assigned_agent_id": ticket.assigned_agent_id,
                "similarity": round(float(score), 4),
            })

    matches.sort(key=lambda item: item["similarity"], reverse=True)

    return matches[:limit]