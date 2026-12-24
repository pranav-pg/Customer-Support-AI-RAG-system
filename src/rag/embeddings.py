
"""
Embedding generation service for the customer support RAG system.

Uses Sentence Transformers to convert text into semantic vectors.
"""

from typing import Sequence
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from src.config import settings
from src.logger import setup_logger

logger = setup_logger(__name__)

class EmbeddingService:
    """
    Generate semantic embeddings for documents and queries.

    The embedding model is loaded once and reused for all
    embedding operations.
    """

    def __init__(self, model_name: str = settings.embedding_model_name,) -> None:
        """
        Initialize the Sentence Transformer model.

        Args:
            model_name: Hugging Face embedding model identifier.

        Raises:
            RuntimeError: If the embedding model cannot be loaded.
        """
        self.model_name = model_name

        try:
            logger.info(
                "Loading embedding model: %s",
                self.model_name,
            )

            self.model = SentenceTransformer(
                self.model_name,
                device="cpu",
            )

            self.embedding_dimension = (
                self.model.get_embedding_dimension()
            )

            if self.embedding_dimension is None:
                raise RuntimeError(
                    "Unable to determine embedding dimension."
                )

            logger.info(
                "Embedding model loaded successfully. "
                "Dimension: %d",
                self.embedding_dimension,
            )

        except Exception as error:
            logger.exception(
                "Failed to load embedding model: %s",
                self.model_name,
            )

            raise RuntimeError(
                "Embedding model initialization failed."
            ) from error

    
    
    def generate_embeddings(self,texts: Sequence[str],) -> np.ndarray:
        """
        Generate semantic embeddings for a collection of texts.

        Args:
            texts: Text strings to convert into embeddings.

        Returns:
            np.ndarray: Two-dimensional embedding matrix.

        Raises:
            ValueError: If input is empty or contains invalid text.
            RuntimeError: If embedding generation fails.
        """
        if len(texts) == 0:
            raise ValueError("Text collection cannot be empty.")

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "All inputs must be non-empty strings."
            )

        try:
            embeddings = self.model.encode(
                list(texts),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=True,
            )

            embeddings = np.asarray(
                embeddings,
                dtype=np.float32,
            )

            if embeddings.ndim != 2:
                raise RuntimeError(
                    "Unexpected embedding output dimensions."
                )

            logger.info(
                "Generated embeddings for %d texts. Shape: %s",
                len(texts),
                embeddings.shape,
            )

            return embeddings

        except Exception as error:
            logger.exception("Embedding generation failed.")

            raise RuntimeError(
                "Unable to generate text embeddings."
            ) from error
    
    def generate_document_embeddings(self,documents: list[Document],) -> np.ndarray:
        """
        Generate embeddings for LangChain document chunks.

        Args:
            documents: List of document chunks.

        Returns:
            np.ndarray: Document embedding matrix.
        """
        if not documents:
            raise ValueError("Document list cannot be empty.")

        texts = [
            document.page_content
            for document in documents
        ]

        return self.generate_embeddings(texts)

    def generate_query_embedding(self,query: str,) -> np.ndarray:
        """
        Generate an embedding for a customer query.

        Args:
            query: Customer's natural-language question.

        Returns:
            np.ndarray: One-dimensional query embedding.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Customer query cannot be empty."
            )

        query_embedding = self.generate_embeddings([query])

        return query_embedding[0]
