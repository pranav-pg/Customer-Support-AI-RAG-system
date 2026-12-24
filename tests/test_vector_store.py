
"""Integration test for the FAISS vector store."""

from src.rag.loader import DocumentLoader
from src.rag.cleaner import TextCleaner
from src.rag.splitter import TextChunker
from src.rag.embeddings import EmbeddingService
from src.rag.vector_store import FaissVectorStore


def test_faiss_vector_store() -> None:
    """Test document indexing, persistence, loading, and retrieval."""

    # Prepare document chunks using the existing pipeline.
    loader = DocumentLoader()
    cleaner = TextCleaner()
    chunker = TextChunker()

    documents = loader.load_directory("data/knowledge_base")
    cleaned_documents = cleaner.clean_documents(documents)
    chunks = chunker.split_documents(cleaned_documents)

    if not chunks:
        raise ValueError("No document chunks available for indexing.")

    # Build and persist the FAISS index.
    embedding_service = EmbeddingService()
    vector_store = FaissVectorStore(embedding_service)

    vector_store.build(chunks)
    vector_store.save()

    # Search for relevant information.
    query = "How can I request a refund?"
    results = vector_store.search(query, k=3)

    print(f"\nCustomer query: {query}")
    print(f"Retrieved chunks: {len(results)}")

    for index, (document, score) in enumerate(results, start=1):
        print(f"\nResult {index}")
        print(f"Distance score: {score:.4f}")
        print(f"Source: {document.metadata.get('source', 'Unknown')}")
        print(f"Content: {document.page_content[:300]}")

    # Verify that the saved index can be loaded again.
    loaded_store = FaissVectorStore(embedding_service)
    loaded_store.load()

    loaded_results = loaded_store.search(query, k=3)
    assert loaded_results, "No results returned after loading the index."
    # Verify PDF page metadata survives FAISS persistence.
    policy_results = loaded_store.search(
        query="What are the response and resolution time targets for critical priority tickets?",
        k=5,
    )

    policy_documents = [
        document
        for document, score in policy_results
        if document.metadata.get("source") == "customer_support_policy.pdf"
    ]

    assert policy_documents, "Policy PDF was not retrieved from FAISS."

    for document in policy_documents:
        assert document.metadata.get("page") == 1, (
            f"Incorrect PDF page metadata: {document.metadata}"
        )

        print(
            "Verified PDF metadata:",
            document.metadata.get("source"),
            "Page:",
            document.metadata.get("page"),
        )

    print("\nFAISS vector store test completed successfully.")

    
if __name__ == "__main__":
    test_faiss_vector_store()
