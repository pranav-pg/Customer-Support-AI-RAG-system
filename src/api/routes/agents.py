"""API routes for secure support agent management."""

import os
import secrets

from dotenv import load_dotenv
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Header
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.database import get_db
from src.models import Agent
from src.auth import (
    hash_password,
    verify_password,
    create_agent_access_token,
    get_current_agent,
)
from src.api.schemas import (
    AgentProvision,
    AgentLogin,
    AgentTokenResponse,
    AgentResponse
)


BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")
router = APIRouter(prefix="/agents", tags=["Agents"])


def verify_admin_key(x_admin_key: str = Header(..., alias="X-Admin-Key"),):
    """Allow agent provisioning only with the administrator key."""

    admin_key = os.getenv("AGENT_ADMIN_KEY")
    if not admin_key:
        raise HTTPException(
            status_code=503,
            detail="Agent provisioning is not configured.",
        )

    if not secrets.compare_digest(x_admin_key, admin_key):
        raise HTTPException(
            status_code=403,
            detail="Invalid administrator key.",
        )


@router.post("/", response_model=AgentResponse, status_code=201)
def create_agent( agent_data: AgentProvision, db: Session = Depends(get_db),  _: None = Depends(verify_admin_key),):
    """Create an agent account using administrator authorization."""
    agent = Agent(
        name=agent_data.name.strip(),
        email=str(agent_data.email).lower(),
        team=agent_data.team,
        password_hash=hash_password(agent_data.password),
        is_active=True,
    )

    try:
        db.add(agent)
        db.commit()
        db.refresh(agent)
        return agent

    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="An agent with this email already exists.",
        ) from error


@router.post("/login", response_model=AgentTokenResponse)
def login_agent(
    login_data: AgentLogin,
    db: Session = Depends(get_db),
):
    """Authenticate an agent and return an access token."""

    email = str(login_data.email).lower()

    agent = db.scalar(
        select(Agent).where(Agent.email == email)
    )

    if (
        agent is None
        or agent.password_hash is None
        or not agent.is_active
        or not verify_password(login_data.password, agent.password_hash)
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password.",
        )

    token = create_agent_access_token(agent.id)

    return {
        "access_token": token,
        "token_type": "bearer",
        "agent": agent,
    }

@router.get("/", response_model=list[AgentResponse])
def get_agents(db: Session = Depends(get_db),current_agent: Agent = Depends(get_current_agent),):
    """Retrieve agents for an authenticated agent."""

    return db.scalars(
        select(Agent).order_by(Agent.id)
    ).all()


@router.get("/{agent_id}", response_model=AgentResponse)
def get_agent(agent_id: int,db: Session = Depends(get_db),current_agent: Agent = Depends(get_current_agent),):
    """Retrieve an agent by ID for an authenticated agent."""

    agent = db.get(Agent, agent_id)

    if agent is None:
        raise HTTPException(
            status_code=404,
            detail="Agent not found.",
        )

    return agent