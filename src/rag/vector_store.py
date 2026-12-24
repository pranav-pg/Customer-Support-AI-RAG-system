
"""FAISS vector storage and semantic retrieval."""

from pathlib import Path
from typing import Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from src.logger import setup_logger
from src.rag.embeddings import EmbeddingService


logger = setup_logger(__name__)


class EmbeddingAdapter(Embeddings):
    """Adapt the project's EmbeddingService to LangChain's interface."""

    def __init__(self, embedding_service: EmbeddingService) -> None:
        self.embedding_service = embedding_service

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for document texts."""
        embeddings = self.embedding_service.generate_embeddings(texts)
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a single search query."""
        embedding = self.embedding_service.generate_query_embedding(text)
        return embedding.tolist()


class FaissVectorStore:
    """Build, persist, load, and search a FAISS vector index."""

    def __init__(self,embedding_service: EmbeddingService,storage_path: str = "data/vector_store",) -> None:

        self.embeddings = EmbeddingAdapter(embedding_service)
        self.storage_path = Path(storage_path)
        self.vector_store: FAISS | None = None

    def build(self, documents: Sequence[Document]) -> None:

        """Create a FAISS index from document chunks."""

        if not documents:
            raise ValueError("Cannot build a vector store from empty documents.")

        try:
            self.vector_store = FAISS.from_documents(
                documents=list(documents),
                embedding=self.embeddings,
            )
            logger.info(
                "FAISS index created with %d document chunks.",
                len(documents),
            )
        except Exception as error:
            logger.exception("Failed to create FAISS index.")
            raise RuntimeError("Unable to build FAISS vector store.") from error

    def save(self) -> None:
        """Save the FAISS index to the configured storage directory."""
        if self.vector_store is None:
            raise RuntimeError("No FAISS index exists. Build or load one first.")

        try:
            self.storage_path.mkdir(parents=True, exist_ok=True)
            self.vector_store.save_local(str(self.storage_path))
            logger.info("FAISS index saved to %s.", self.storage_path)
        except Exception as error:
            logger.exception("Failed to save FAISS index.")
            raise RuntimeError("Unable to save FAISS vector store.") from error

    def load(self) -> None:
        """Load a previously saved FAISS index.

        Only load index files created by this trusted application.
        """
        if not (self.storage_path / "index.faiss").is_file():
            raise FileNotFoundError(
                f"No FAISS index found at {self.storage_path}"
            )

        try:
            self.vector_store = FAISS.load_local(
                str(self.storage_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.info("FAISS index loaded from %s.", self.storage_path)
        except Exception as error:
            logger.exception("Failed to load FAISS index.")
            raise RuntimeError("Unable to load FAISS vector store.") from error

    def search(self,query: str,k: int = 3, filters: dict[str,str]|None=None,) -> list[tuple[Document, float]]:
        """Retrieve relevant chunks, optionally filtering by metadata."""

        if self.vector_store is None:
            raise RuntimeError("Build or load the FAISS index before searching.")

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if k < 1:
            raise ValueError("k must be at least 1.")

        try:
            # Retrieve extra candidates so filtering has enough documents.
            candidate_k=max(k*10,30)
            results = self.vector_store.similarity_search_with_score(
                query=query,
                k=candidate_k,
            )
            if filters:
                results=[(document, score)
                for document,score in results
                if self._matches_filters(document,filters)
                ]

            logger.info(
                "Retrieved %d relevant chunks for a query.",len(results),)
            results = results[:k]

            logger.info( "Retrieved %d relevant chunks after metadata filtering.",len(results),)

            return results

        except Exception as error:
            logger.exception("FAISS similarity search failed.")
            raise RuntimeError("Unable to search FAISS vector store.") from error

    @staticmethod
    def _matches_filters( document: Document,filters: dict[str, str],) -> bool:
        """Check whether document metadata matches requested filters."""

        metadata = document.metadata

        for key, expected_value in filters.items():
            actual_value = metadata.get(key)

            # General policy documents remain eligible for filtered searches.
            if key in {"category","team" } and actual_value in{
                "all","General Support"
            }:
                continue
 
            if actual_value != expected_value:
                return False

        return True