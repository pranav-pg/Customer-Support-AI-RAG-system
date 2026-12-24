
"""
Local LLM service using Ollama and LangChain.
"""

from langchain_ollama import ChatOllama
from src.logger import setup_logger

logger = setup_logger(__name__)


class LLMService:
    """Initialize and manage the local Ollama language model."""

    def __init__(self, model_name: str = "llama3.2:3b", temperature: float = 0.0) -> None:
        """
        Initialize the Ollama chat model.

        Args:
            model_name: Installed Ollama model name.
            temperature: Controls response randomness.
        """
        self.model_name = model_name

        try:
            self.llm = ChatOllama(
                model=self.model_name,
                temperature=temperature,
            )

            logger.info(
                "Ollama LLM initialized successfully: %s",
                self.model_name,
            )

        except Exception as error:
            logger.exception("Ollama initialization failed.")

            raise RuntimeError(
                "Unable to initialize Ollama LLM."
            ) from error

    def get_model(self) -> ChatOllama:
        """Return the initialized LangChain chat model."""
        return self.llm


def get_llm() -> ChatOllama:
    """Create and return the default Ollama chat model."""
    service = LLMService()
    return service.get_model()
