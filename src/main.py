
"""
Main FastAPI application.
"""

from fastapi import FastAPI

from src.api.routes.rag import router as rag_router
from src.api.routes.analytics import router as analytics_router
from src.api.routes.interactions import router as interactions_router
from src.api.routes.agents import router as agents_router
from src.api.routes.health import router as health_router
from src.api.routes.customers import router as customer_router
from src.api.routes.database_test import router as database_router
from src.api.routes.tickets import router as tickets_router
from src.logger import setup_logger

logger = setup_logger(__name__)

app = FastAPI(
    title="Customer Support Ticket Management API",
    description=(
        "REST API for customer support ticket management "
        "and AI-powered knowledge assistance."
    ),
    version="1.0.0",
)

app.include_router(health_router)
app.include_router(database_router)
app.include_router(tickets_router)
app.include_router(customer_router)
app.include_router(agents_router)
app.include_router(rag_router)
app.include_router(interactions_router)
app.include_router(analytics_router)

@app.get("/")
def root() -> dict[str, str]:
    """Return API welcome message."""

    return {
        "message": "Welcome to Customer Support Ticket Management API."
    }

logger.info("FastAPI application initialized successfully.")
