
"""
Test Sentence Transformer embedding generation.
"""

from src.rag.loader import DocumentLoader
from src.rag.cleaner import TextCleaner
from src.rag.splitter import TextChunker
from src.rag.embeddings  import EmbeddingService

from src.config import settings
from src.logger import setup_logger


logger = setup_logger(__name__)

def main() -> None:
    """Generate and inspect embeddings for document chunks."""

    try:
        # Step 1: Load documents.
        loader = DocumentLoader()

        documents = loader.load_directory(
            settings.knowledge_base_directory
        )

        # Step 2: Clean documents.
        cleaner = TextCleaner()
        cleaned_documents = cleaner.clean_documents(
            documents
        )

        # Step 3: Split documents into chunks.
        chunker = TextChunker(
            chunk_size=500,
            chunk_overlap=100,
        )

        chunks = chunker.split_documents(
            cleaned_documents
        )

        # Step 4: Load embedding service.
        embedding_service = EmbeddingService()

        # Step 5: Generate document embeddings.
        embeddings = (
            embedding_service.generate_document_embeddings(
                chunks
            )
        )

        print("\nTotal chunks:", len(chunks))
        print("Embedding shape:", embeddings.shape)
        print(
            "Embedding dimension:",
            embedding_service.embedding_dimension,
        )

        print("\nFirst chunk embedding:")
        print(embeddings[0][:10])

        # Step 6: Test customer query embedding.
        query = "How can I request a refund?"

        query_embedding = (
            embedding_service.generate_query_embedding(
                query
            )
        )

        print("\nCustomer query:", query)
        print("Query embedding shape:", query_embedding.shape)

        logger.info(
            "Embedding service test completed successfully."
        )

    except Exception:
        logger.exception(
            "Embedding service test failed."
        )


if __name__ == "__main__":
    main()
