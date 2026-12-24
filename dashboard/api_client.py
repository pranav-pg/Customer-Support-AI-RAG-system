
"""Client for communicating with the Customer Support FastAPI backend."""
import logging
import os
from typing import Any
import requests
from requests.exceptions import RequestException
from src.logger import setup_logger


class APIClientError(Exception):
    """Raised when communication with the backend fails."""


class APIClient:
    """Handle communication between Streamlit and FastAPI."""

    def __init__(self, base_url: str | None = None,access_token:str|None=None) -> None:
        self.base_url = (base_url or os.getenv("API_BASE_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.access_token=access_token
        self.session = requests.Session()
        self.logger = setup_logger("dashboard.api_client")

    def close(self) -> None:
        """Close the HTTP session."""
        self.session.close()

    def _request(self,method: str, endpoint: str, timeout: tuple[float, float]=(5,30), **kwargs: Any,) -> Any:
        """Send an HTTP request and return its JSON response."""
        url = f"{self.base_url}{endpoint}"

        try:
            headers =dict(kwargs.pop("headers", {})or{})
            if self.access_token:
                 headers["Authorization"] = f"Bearer {self.access_token}"

            response = self.session.request(
                method=method,
                url=url,
                timeout=timeout,
                headers=headers,
                **kwargs,
            )
            response.raise_for_status()

            if not response.content:
                return {}

            return response.json()

        except RequestException as exc:
            self.logger.exception("API request failed: %s %s", method, url)
            detail = str(exc)

            if exc.response is not None:
                try:
                    detail = exc.response.json().get(
                        "detail", detail
                    )
                except ValueError:
                    detail = exc.response.text or detail

            raise APIClientError(f"Backend request failed: {detail}") from exc

        except ValueError as exc:
            self.logger.exception("Invalid JSON response from: %s", url)
            raise APIClientError("The backend returned an invalid JSON response." ) from exc
        
    def create_agent_ticket_interaction(self,ticket_id: int,message: str,) -> dict[str, Any]:
        """Send an agent reply using the agent-authenticated endpoint."""

        data = self.post(
            f"/tickets/{ticket_id}/agent-interactions",
            {"message": message.strip()},
        )

        if not isinstance(data, dict):
            raise APIClientError("Invalid interaction response received.")

        return data


    def get_agent_ticket_interactions(self,ticket_id: int,) -> list[dict[str, Any]]:
        """Retrieve a ticket conversation using agent authentication."""

        data = self.get(
            f"/tickets/{ticket_id}/agent-interactions"
        )

        if not isinstance(data, list):
            raise APIClientError("Invalid interaction data received.")

        return data

    def get(self, endpoint: str) -> Any:
        """Send a GET request."""
        return self._request("GET", endpoint)

    def post(self,endpoint: str,payload: dict[str, Any] | None = None,) -> Any:
        """Send a POST request."""
        return self._request("POST",endpoint,json=payload or {},)

    def patch(self,endpoint: str,payload: dict[str, Any],) -> Any:
        """Send a PATCH request."""
        return self._request("PATCH",endpoint,json=payload,)

    def get_tickets(self) -> list[dict[str, Any]]:
        """Retrieve all support tickets."""
        data = self.get("/tickets/")

        if not isinstance(data, list):
            raise APIClientError("Invalid ticket data received from the backend.")
        return data

    def get_ticket(self, ticket_id: int) -> dict[str, Any]:
        """Retrieve a ticket by ID."""
        data = self.get(f"/tickets/{ticket_id}")

        if not isinstance(data, dict):
            raise APIClientError("Invalid ticket details received.")

        return data
    def get_agent_ticket(self, ticket_id: int) -> dict[str, Any]:
        """Retrieve any ticket using an agent token."""

        data = self.get(f"/tickets/agent/{ticket_id}")

        if not isinstance(data, dict):
            raise APIClientError("Invalid ticket details received.")

        return data


    def get_agent_ticket_history(
        self,
        ticket_id: int,
    ) -> list[dict[str, Any]]:
        """Retrieve any ticket's history using an agent token."""

        data = self.get(f"/tickets/agent/{ticket_id}/history")

        if not isinstance(data, list):
            raise APIClientError("Invalid ticket history received.")

        return data

    def get_ticket_history(self,ticket_id: int,) -> Any:
        """Retrieve ticket status history."""
        return self.get(f"/tickets/{ticket_id}/history")
    
    def get_ticket_interactions(self,ticket_id: int,) -> list[dict[str, Any]]:
        """Retrieve conversation messages for a ticket."""
        data = self.get(f"/tickets/{ticket_id}/interactions"  )

        if not isinstance(data, list):
            raise APIClientError("Invalid interaction data received.")

        return data
    def get_agent_ticket_interactions(self,ticket_id: int,) -> list[dict[str, Any]]:
        """Retrieve a ticket conversation using an agent token."""

        data = self.get(
            f"/tickets/{ticket_id}/agent-interactions"
        )

        if not isinstance(data, list):
            raise APIClientError("Invalid agent interaction data received.")

        return data


    def create_agent_ticket_interaction(
        self,
        ticket_id: int,
        message: str,
    ) -> dict[str, Any]:
        """Send an agent reply using an agent token."""

        data = self.post(
            f"/tickets/{ticket_id}/agent-interactions",
            {"message": message.strip()},
        )

        if not isinstance(data, dict):
            raise APIClientError("Invalid agent interaction response.")

        return data

    def create_ticket_interaction( self,ticket_id: int,message: str) -> dict[str, Any]:
        """Send an agent reply to a customer."""

        data = self.post(f"/tickets/{ticket_id}/interactions",
            {"message": message.strip(),},
        )

        if not isinstance(data, dict):
            raise APIClientError("Invalid interaction response received.")
        return data


    def update_ticket_status(self,ticket_id: int,status: str,) -> Any:
        """Update a ticket's status."""
        return self.patch( f"/tickets/{ticket_id}/status", {"status": status},)

    def analyze_ticket(self, ticket_id: int) -> Any:
        """Run AI analysis on a ticket."""
        return self._request("POST",f"/tickets/{ticket_id}/analyze",timeout=(5,180))

    def get_analytics_summary(self) -> dict[str, Any]:
        data = self.get("/analytics/summary")

        if not isinstance(data, dict):
            raise APIClientError("Invalid analytics response.")
        return data
    def get_my_tickets(self) -> list[dict[str, Any]]:
        """Retrieve only the logged-in customer's tickets."""

        data = self.get("/tickets/my")

        if not isinstance(data, list):
            raise APIClientError("Invalid customer ticket data received.")

        return data