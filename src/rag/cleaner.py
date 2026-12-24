
"""
Text cleaning and preprocessing module for the RAG pipeline.
"""

import re
import html

from langchain_core.documents import Document
from src.logger import setup_logger


logger = setup_logger(__name__)


class TextCleaner:
    """
    Clean extracted document text while preserving its meaning.

    This class normalizes whitespace, HTML entities,
    HTML tags and unwanted control characters.
    """

    def clean_text(self, text: str) -> str:
        """
        Clean a text string.

        Args:
            text: Raw extracted document text.

        Returns:
            str: Cleaned text.

        Raises:
            TypeError: If input is not a string.
            ValueError: If input is empty.
        """
        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        if not text.strip():
            raise ValueError("Input text cannot be empty.")

        try:
            # Decode HTML entities.
            text = html.unescape(text)

            # Remove HTML tags.
            text = re.sub(r"<[^>]+>", " ", text)

            # Remove unwanted control characters.
            text = re.sub(
                r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]",
                " ",
                text,
            )

            # Normalize whitespace.
            text = re.sub(r"\s+", " ", text)

            text = text.strip()

            if not text:
                raise ValueError(
                    "Text became empty after cleaning."
                )

            return text

        except ValueError:
            raise

        except Exception as error:
            logger.exception("Text cleaning failed.")

            raise RuntimeError(
                "Unable to clean document text."
            ) from error


    def clean_documents(self,documents: list[Document],) -> list[Document]:
        """
        Clean the contents of multiple LangChain documents.

        Original metadata is preserved.

        Args:
            documents: List of LangChain Document objects.

        Returns:
            list[Document]: Cleaned documents.
        """
        if not isinstance(documents, list):
            raise TypeError("Documents must be provided as a list.")

        cleaned_documents = []

        for document in documents:
            try:
                cleaned_text = self.clean_text(
                    document.page_content
                )

                cleaned_document = Document(
                    page_content=cleaned_text,
                    metadata=document.metadata.copy(),
                )

                cleaned_documents.append(cleaned_document)

            except (TypeError, ValueError):
                logger.exception(
                    "Skipping document with invalid content: %s",
                    document.metadata.get("source", "unknown"),
                )

        logger.info(
            "Successfully cleaned %d out of %d documents.",
            len(cleaned_documents),
            len(documents),
        )

        return cleaned_documents
