
import os
import jwt
from dotenv import load_dotenv
from pathlib import Path
from datetime import datetime, timedelta, timezone
from pwdlib import PasswordHash
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session
from src.database import get_db
from src.models import Customer,Agent
 
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
password_hash = PasswordHash.recommended()
security = HTTPBearer(auto_error=False)
SECRET_KEY = os.getenv("JWT_SECRET_KEY")

if not SECRET_KEY:
    raise RuntimeError("JWT_SECRET_KEY environment variable is not configured.")

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

def hash_password(password: str) -> str:
    """Convert a plain password into a secure hash."""
    return password_hash.hash(password)


def verify_password(plain_password: str,hashed_password: str,) -> bool:
    """Check whether the entered password matches the hash."""
    return password_hash.verify(plain_password, hashed_password,)

def create_access_token(user_id: int, user_type: str = "customer") -> str:
    """Create a signed JWT access token for a customer or agent."""

    if user_type not in ("customer", "agent"):
        raise ValueError("Invalid user type.")

    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=ACCESS_TOKEN_EXPIRE_MINUTES
    )

    payload = {
        "sub": str(user_id),
        "exp": expires_at,
        "type": user_type,
    }

    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def get_current_customer(credentials: HTTPAuthorizationCredentials = Depends(security),db: Session = Depends(get_db),) -> Customer:
    """Identify the authenticated customer from their JWT."""
   
    if credentials is None:
        raise HTTPException(status_code=401,detail="Authentication required.")

    try:
        payload = jwt.decode(
            credentials.credentials,
            SECRET_KEY,
            algorithms=[ALGORITHM],
        )
        # esure this token belongs to a customer
        if payload.get("type")!="customer":
            raise HTTPException(status_code=401,detail="Invalid authentication token.")

        customer_id = int(payload["sub"])

    except (jwt.InvalidTokenError, KeyError, TypeError, ValueError):
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired authentication token.",
        )

    customer = db.get(Customer, customer_id)

    if customer is None:
        raise HTTPException(status_code=401,detail="Customer account not found.",)
    return customer

def create_agent_access_token(agent_id: int) -> str:
    """Create a signed JWT access token for an agent."""
    return create_access_token(agent_id, user_type="agent")

def get_current_agent(credentials: HTTPAuthorizationCredentials = Depends(security),db: Session = Depends(get_db),) -> Agent:
    """Identify the authenticated active agent from their JWT."""

    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
        )
    try:
        payload = jwt.decode(
            credentials.credentials,
            SECRET_KEY,
            algorithms=[ALGORITHM],
        )

        if payload.get("type") != "agent":
            raise HTTPException(
                status_code=401,
                detail="Invalid agent authentication token.",
            )

        agent_id = int(payload["sub"])

    except (jwt.InvalidTokenError, KeyError, TypeError, ValueError):
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired authentication token.",
        )

    agent = db.get(Agent, agent_id)

    if agent is None or not agent.is_active:
        raise HTTPException(
            status_code=401,
            detail="Agent account not found or inactive.",
        )

    return agent