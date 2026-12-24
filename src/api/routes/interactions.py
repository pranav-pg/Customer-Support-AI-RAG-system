
"""API routes for customer and agent ticket interactions."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.auth import get_current_customer, get_current_agent
from src.database import get_db
from src.models import Ticket, Customer, Agent, CustomerInteraction
from src.api.schemas import InteractionCreate, InteractionResponse


router = APIRouter(
    prefix="/tickets",
    tags=["Ticket Interactions"],
)


# --------------------------------------------------
# CUSTOMER ENDPOINTS
# --------------------------------------------------

@router.post(
    "/{ticket_id}/interactions",
    response_model=InteractionResponse,
    status_code=201,
)
def create_interaction(
    ticket_id: int,
    interaction_data: InteractionCreate,
    db: Session = Depends(get_db),
    current_customer: Customer = Depends(get_current_customer),
):
    """Allow a customer to send a message on their own ticket."""

    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")

    if ticket.customer_id != current_customer.id:
        raise HTTPException(
            status_code=403,
            detail="You are not authorized to access this ticket.",
        )

    message = interaction_data.message.strip()

    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")

    interaction = CustomerInteraction(
        ticket_id=ticket_id,
        customer_id=current_customer.id,
        agent_id=None,
        sender_type="customer",
        message=message,
    )

    try:
        db.add(interaction)
        db.commit()
        db.refresh(interaction)
        return interaction
    except Exception as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to save interaction.",
        ) from error


@router.get(
    "/{ticket_id}/interactions",
    response_model=list[InteractionResponse],
)
def get_interactions(
    ticket_id: int,
    db: Session = Depends(get_db),
    current_customer: Customer = Depends(get_current_customer),
):
    """Allow a customer to view messages on their own ticket."""

    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")

    if ticket.customer_id != current_customer.id:
        raise HTTPException(
            status_code=403,
            detail="You are not authorized to view these messages.",
        )

    return db.scalars(
        select(CustomerInteraction)
        .where(CustomerInteraction.ticket_id == ticket_id)
        .order_by(CustomerInteraction.created_at.asc())
    ).all()


# --------------------------------------------------
# AGENT ENDPOINTS
# --------------------------------------------------

@router.post(
    "/{ticket_id}/agent-interactions",
    response_model=InteractionResponse,
    status_code=201,
)
def create_agent_interaction(
    ticket_id: int,
    interaction_data: InteractionCreate,
    db: Session = Depends(get_db),
    current_agent: Agent = Depends(get_current_agent),
):
    """Allow an authenticated agent to reply to a ticket."""

    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")

    message = interaction_data.message.strip()

    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")

    interaction = CustomerInteraction(
        ticket_id=ticket_id,
        customer_id=None,
        agent_id=current_agent.id,
        sender_type="agent",
        message=message,
    )

    try:
        db.add(interaction)
        db.commit()
        db.refresh(interaction)
        return interaction
    except Exception as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to save agent reply.",
        ) from error


@router.get(
    "/{ticket_id}/agent-interactions",
    response_model=list[InteractionResponse],
)
def get_agent_interactions(
    ticket_id: int,
    db: Session = Depends(get_db),
    current_agent: Agent = Depends(get_current_agent),
):
    """Allow an authenticated agent to view a ticket conversation."""

    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")

    return db.scalars(
        select(CustomerInteraction)
        .where(CustomerInteraction.ticket_id == ticket_id)
        .order_by(CustomerInteraction.created_at.asc())
    ).all()
@router.post(
    "/{ticket_id}/agent-interactions",
    response_model=InteractionResponse,
    status_code=201,
)
def create_agent_interaction(
    ticket_id: int,
    interaction_data: InteractionCreate,
    db: Session = Depends(get_db),
    current_agent: Agent = Depends(get_current_agent),
):
    """Allow an authenticated agent to reply to any ticket."""

    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail="Ticket not found.",
        )

    interaction = CustomerInteraction(
        ticket_id=ticket_id,
        customer_id=None,
        agent_id=current_agent.id,
        sender_type="agent",
        message=interaction_data.message.strip(),
    )

    try:
        db.add(interaction)
        db.commit()
        db.refresh(interaction)
        return interaction

    except Exception as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to save agent reply.",
        ) from error


@router.get(
    "/{ticket_id}/agent-interactions",
    response_model=list[InteractionResponse],
)
def get_agent_interactions(
    ticket_id: int,
    db: Session = Depends(get_db),
    current_agent: Agent = Depends(get_current_agent),
):
    """Allow an authenticated agent to view any ticket conversation."""

    ticket = db.get(Ticket, ticket_id)

    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail="Ticket not found.",
        )

    return db.scalars(
        select(CustomerInteraction)
        .where(CustomerInteraction.ticket_id == ticket_id)
        .order_by(CustomerInteraction.created_at.asc())
    ).all()