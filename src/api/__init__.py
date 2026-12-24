
"""
Health check API endpoint.
"""

from fastapi import APIRouter

router = APIRouter(
    prefix="/health",
    tags=["Health"],
)


@router.get("/")
def health_check() -> dict[str, str]:
    """Check whether the API is running."""

    return {
        "status": "success",
        "message": "Customer Support API is running.",
    }
