
"""API endpoints for customer support tickets."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from sqlalchemy import select
from src.logger import setup_logger
from src.api.routes.rag import get_rag_service
from src.api.schemas import TicketStatusHistoryResponse
from src.database import get_db
from src.models import Customer, Agent, Ticket, AIPrediction, TicketStatusHistory
from src.api.schemas import TicketCreate, TicketResponse, TicketStatusUpdate
from src.ml.duplicate_detector import find_similar_tickets,find_similar_resolved_tickets
from src.ml.ticket_classifier import analyze_ticket, recommend_support_team,find_support_agent
from src.auth import get_current_customer,get_current_agent

router = APIRouter(prefix="/tickets", tags=["Tickets"])

logger=setup_logger(__name__)

@router.post("/",response_model=TicketResponse,status_code=status.HTTP_201_CREATED,)
def create_ticket(ticket_data: TicketCreate,db: Session = Depends(get_db),current_customer: Customer = Depends(get_current_customer),):
    """Create a ticket for the authenticated customer."""

    ticket = Ticket(
        customer_id=current_customer.id,
        assigned_agent_id=None,
        subject=ticket_data.subject.strip(),
        description=ticket_data.description.strip(),
        status="open",
    )

    try:
        logger.info(
            "Creating ticket for customer_id=%s",
            current_customer.id,
        )

        db.add(ticket)
        db.flush()

        history = TicketStatusHistory(
            ticket_id=ticket.id,
            old_status=None,
            new_status="open",
            note="Ticket created.",
        )

        db.add(history)
        db.commit()
        db.refresh(ticket)

        logger.info(
            "Ticket created successfully: ticket_id=%s",
            ticket.id,
        )

        return ticket

    except Exception as error:
        db.rollback()

        logger.exception(
            "Failed to create ticket for customer_id=%s",
            current_customer.id,
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to create ticket.",
        ) from error
@router.get("/my", response_model=list[TicketResponse])
def get_my_tickets(
    db: Session = Depends(get_db),
    current_customer: Customer = Depends(get_current_customer),
):
    """Return only tickets belonging to the logged-in customer."""

    return db.scalars(
        select(Ticket)
        .where(Ticket.customer_id == current_customer.id)
        .order_by(Ticket.id.desc())
    ).all()

@router.get("/{ticket_id}", response_model=TicketResponse)
def get_ticket(ticket_id: int,db: Session = Depends(get_db),current_customer: Customer = Depends(get_current_customer),):
    """Retrieve a ticket belonging to the authenticated customer."""
    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail="Ticket not found.",
        )

    if ticket.customer_id != current_customer.id:
        raise HTTPException(
            status_code=403,
            detail="You are not authorized to access this ticket.",
        )

    logger.info("Ticket retrieved successfully: ticket_id=%s", ticket.id)

    return ticket
@router.get("/agent/{ticket_id}", response_model=TicketResponse)
def get_agent_ticket(
    ticket_id: int,
    db: Session = Depends(get_db),
    current_agent: Agent = Depends(get_current_agent),
):
    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail="Ticket not found.",
        )

    return ticket

@router.get("/", response_model=list[TicketResponse])
def get_tickets(db: Session = Depends(get_db),current_agent:Agent=Depends(get_current_agent)):
    """Allow an authenticated agent to view any tickets."""
    logger.info("Retrieving all tickets.")

    tickets=db.scalars(select(Ticket).order_by(Ticket.id.desc())).all()
    
    logger.info("Retrieved %s tickets successfully.", len(tickets))
    return tickets


@router.patch("/{ticket_id}/status", response_model=TicketResponse)
def update_ticket_status(ticket_id: int,status_data: TicketStatusUpdate,db: Session = Depends(get_db)):
    """Update ticket status and record status history."""

    allowed_statuses = {
        "open",
        "in_progress",
        "pending",
        "resolved",
        "closed",
    }

    new_status = status_data.status.strip().lower()

    if new_status not in allowed_statuses:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status. Allowed values: {sorted(allowed_statuses)}",
        )

    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail="Ticket not found.",
        )

    old_status = ticket.status

    if old_status == new_status:
        return ticket
        logger.info("Updating ticket status: ticket_id=%s | old_status=%s | new_status=%s",ticket.id,old_status,new_status)

    try:
        ticket.status = new_status

        history = TicketStatusHistory(
            ticket_id=ticket.id,
            old_status=old_status,
            new_status=new_status,
            note=status_data.note or "Ticket status updated.",
        )

        db.add(history)
        db.commit()
        db.refresh(ticket)
        logger.info("Ticket status updated successfully: ticket_id=%s | status=%s",ticket.id,ticket.status)
        return ticket

    except Exception as error:
        logger.exception("Failed to update ticket status for ticket_id=%s",ticket.id)
        db.rollback()
        raise HTTPException(status_code=500,detail="Unable to update ticket status.",) from error

@router.get("/{ticket_id}/history",response_model=list[TicketStatusHistoryResponse],)
def get_ticket_history(ticket_id: int,db: Session = Depends(get_db),current_agent:Agent= Depends(get_current_agent),):
    """Retrieve the history of a ticket belonging to the customer."""
    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail="Ticket not found.",
        )

    if ticket.customer_id != current_customer.id:
        raise HTTPException(
            status_code=403,
            detail="You are not authorized to access this ticket history.",
        )

    history = db.scalars(
        select(TicketStatusHistory)
        .where(TicketStatusHistory.ticket_id == ticket_id)
        .order_by(TicketStatusHistory.created_at.asc())
    ).all()

    logger.info(
        "Retrieved %s history records for ticket_id=%s",
        len(history),
        ticket_id,
    )

    return history
@router.get(
    "/agent/{ticket_id}/history",
    response_model=list[TicketStatusHistoryResponse],
)
def get_agent_ticket_history(
    ticket_id: int,
    db: Session = Depends(get_db),
    current_agent: Agent = Depends(get_current_agent),
):
    """Allow an authenticated agent to view any ticket's history."""

    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail="Ticket not found.",
        )

    history = db.scalars(
        select(TicketStatusHistory)
        .where(TicketStatusHistory.ticket_id == ticket_id)
        .order_by(TicketStatusHistory.created_at.asc())
    ).all()

    logger.info(
        "Agent %s retrieved history for ticket %s",
        current_agent.id,
        ticket_id,
    )

    return history

@router.post("/{ticket_id}/analyze")
def analyze_existing_ticket(ticket_id: int, db: Session = Depends(get_db),current_agent:Agent=Depends(get_current_agent)):
    """Run AI analysis on an existing support ticket."""

    ticket = db.query(Ticket).filter(Ticket.id == ticket_id).first()

    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found.")

    try:
        logger.info("Starting AI analysis for ticket_id=%s", ticket.id)

        # 1. Run ML analysis
        result = analyze_ticket(
            text=ticket.description,
            subject=ticket.subject,
        )

        logger.info("ML analysis completed | ticket_id=%s | category=%s | sentiment=%s | priority=%s",ticket.id,result["category"],
            result["sentiment"],
            result["priority"],
        )

        # 2. Update ticket
        ticket.priority = result["priority"]
        ticket.category = result["category"]

        # 3. Recommend support team and agent
        recommended_team = recommend_support_team(result["category"])

        agent = (
            find_support_agent(recommended_team, db)
            if recommended_team
            else None
        )

        if agent:
            ticket.assigned_agent_id = agent.id
            logger.info("Assigned ticket_id=%s to agent_id=%s",ticket.id,agent.id,)
        else:
            logger.warning("No active agent found | ticket_id=%s | team=%s",ticket.id,recommended_team,)

        # 4. Find similar tickets
        similar_tickets = find_similar_tickets(
            subject=ticket.subject,
            description=ticket.description,
            db=db,
            exclude_ticket_id=ticket.id,
        )

        resolved_suggestions = find_similar_resolved_tickets(
            subject=ticket.subject,
            description=ticket.description,
            db=db,
            exclude_ticket_id=ticket.id,
        )

        # 5. Generate RAG response
        rag_service = get_rag_service()

        rag_result = rag_service.query(
            question=(
                "Suggest a helpful customer support response for this ticket. "
                f"Subject:{ticket.subject}."
                f"Customer issue: {ticket.description}"
            ),
            filters={
                "category":result["category"],
                "team":recommended_team,
            },
        )

        # 6. Prepare prediction records
        prediction_types = [
            "category",
            "sentiment",
            "intent",
            "priority",
        ]

        # Remove previous predictions of these types for this ticket.
        db.query(AIPrediction).filter(
            AIPrediction.ticket_id == ticket.id,
            AIPrediction.prediction_type.in_(prediction_types),
        ).delete(synchronize_session=False)

        predictions = [
            AIPrediction(
                ticket_id=ticket.id,
                prediction_type="category",
                predicted_value=result["category"],
                confidence=result["category_confidence"],
                model_name="Logistic Regression",
            ),
            AIPrediction(
                ticket_id=ticket.id,
                prediction_type="sentiment",
                predicted_value=result["sentiment"],
                confidence=result["sentiment_confidence"],
                model_name="DistilBERT",
            ),
            AIPrediction(
                ticket_id=ticket.id,
                prediction_type="intent",
                predicted_value=result["intent"],
                confidence=None,
                model_name="SVM",
            ),
            AIPrediction(
                ticket_id=ticket.id,
                prediction_type="priority",
                predicted_value=result["priority"],
                confidence=result["priority_confidence"],
                model_name="SVM Priority Classifier",
            ),
        ]

        db.add_all(predictions)

        # 7. Commit ticket updates and predictions together
        db.commit()

        logger.info("AI analysis saved successfully | ticket_id=%s | predictions=%s",ticket.id,len(predictions),)

        # 8. Return complete analysis
        return {
            "ticket_id": ticket.id,
            **result,
            "saved_predictions": len(predictions),
            "recommended_team": recommended_team,
            "assigned_agent_id": agent.id if agent else None,
            "assigned_agent_name": agent.name if agent else None,
            "similar_tickets": similar_tickets,
            "possible_duplicate": len(similar_tickets) > 0,
            "similar_resolved_tickets": resolved_suggestions,
            "suggested_response": rag_result.answer,
            "rag_sources": rag_result.sources,
        }

    except ValueError as error:
        db.rollback()
        logger.warning("AI analysis validation failed | ticket_id=%s | error=%s",ticket.id,error,)
        raise HTTPException(status_code=400,detail=str(error),) from error

    except Exception:
        db.rollback()
        logger.exception("Unexpected error during AI analysis | ticket_id=%s",ticket.id,)
        raise HTTPException(status_code=500, detail="Unable to analyze ticket.",)
