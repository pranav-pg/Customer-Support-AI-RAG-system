
"""
Test the RAG text cleaning component.
"""

from src.rag.loader import DocumentLoader
from src.rag.cleaner import TextCleaner

from src.config import settings
from src.logger import setup_logger


logger = setup_logger(__name__)


def main() -> None:
    """Load documents and test text preprocessing."""

    try:
        loader = DocumentLoader()
        cleaner = TextCleaner()

        documents = loader.load_directory(
            settings.knowledge_base_directory
        )

        cleaned_documents = cleaner.clean_documents(
            documents
        )

        for index, document in enumerate(
            cleaned_documents,
            start=1,
        ):
            print(f"\nDocument {index}")
            print("Source:", document.metadata["source"])
            print("Cleaned text:", document.page_content[:300])

        logger.info(
            "Text cleaning test completed successfully."
        )

    except Exception:
        logger.exception("Text cleaner test failed.")


if __name__ == "__main__":
    main()
