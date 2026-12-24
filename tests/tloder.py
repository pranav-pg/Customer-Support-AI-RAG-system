
"""
Test the RAG document loading component.
"""

from src.rag.loader import DocumentLoader
from src.config import settings
from src.logger import setup_logger


logger = setup_logger(__name__)


def main() -> None:
    """Load and inspect all knowledge-base documents."""

    loader = DocumentLoader()

    try:
        documents = loader.load_directory(
            settings.knowledge_base_directory
        )

        logger.info(
            "Total documents loaded: %d",
            len(documents),
        )

        for index, document in enumerate(documents, start=1):
            print(f"\nDocument {index}")
            print("Source:", document.metadata["source"])
            print("Type:", document.metadata["file_type"])
            print("Content:", document.page_content[:200])

    except Exception:
        logger.exception("Document loading test failed")


if __name__ == "__main__":
    main()
