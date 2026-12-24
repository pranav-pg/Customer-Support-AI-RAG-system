
"""
Document chunking module for the customer support RAG pipeline.

Uses LangChain's RecursiveCharacterTextSplitter to divide
documents into smaller overlapping text chunks.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.logger import setup_logger

logger = setup_logger(__name__)


class TextChunker:
    """
    Split documents into smaller chunks for embedding and retrieval.
    """

    def __init__(self,chunk_size: int = 500, chunk_overlap: int = 100,) -> None:
        """
        Initialize the text chunker.

        Args:
            chunk_size: Maximum chunk length in characters.
            chunk_overlap: Number of overlapping characters.

        Raises:
            ValueError: If chunk configuration is invalid.
        """
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

        logger.info(
            "TextChunker initialized: size=%d, overlap=%d",
            self.chunk_size,
            self.chunk_overlap,
        )

    def split_documents(self,documents: list[Document],) -> list[Document]:
        """
        Split multiple LangChain documents into chunks.

        Original document metadata is preserved and each chunk
        receives a chunk index and total chunk count.

        Args:
            documents: Cleaned LangChain documents.

        Returns:
            list[Document]: Generated document chunks.

        Raises:
            TypeError: If documents is not a list.
        """
        if not isinstance(documents, list):
            raise TypeError("Documents must be provided as a list.")

        if not documents:
            logger.warning("No documents provided for chunking.")
            return []

        try:
            chunks = self.splitter.split_documents(documents)

            total_chunks = len(chunks)

            for index, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = index
                chunk.metadata["total_chunks"] = total_chunks

            logger.info(
                "Generated %d chunks from %d documents.",
                total_chunks,
                len(documents),
            )

            return chunks

        except Exception as error:
            logger.exception("Document chunking failed.")

            raise RuntimeError(
                "Unable to split documents into chunks."
            ) from error
