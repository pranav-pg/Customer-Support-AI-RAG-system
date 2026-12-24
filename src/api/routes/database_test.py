
"""
Database connection test API.
"""
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.database import get_db

router = APIRouter(
    prefix="/database",
    tags=["Database"],
)


@router.get("/health")
def database_health(db: Session = Depends(get_db),) -> dict[str, str]:
    """Check whether the application can access SQLite."""

    db.execute(text("SELECT 1"))

    return {
        "status": "success",
        "message": "Database connection is working.",
    }
