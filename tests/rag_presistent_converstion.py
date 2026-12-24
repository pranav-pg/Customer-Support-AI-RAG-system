
"""
Integration test for RAG with persistent conversation storage.
"""

from src.database import SessionLocal
from src.rag.conversation_storage import ConversationStorage
from src.rag.rag_pipeline import RAGService
from src.rag.embeddings import EmbeddingService
from src.rag.vector_store import FaissVectorStore


CONVERSATION_ID = "rag_persistence_integration_001"


def test_rag_persistent_conversation():
    """Test persistence across separate RAG service instances."""

    # Step 1: Initialize embedding service.
    embedding_service = EmbeddingService()

    # Step 2: Initialize FAISS vector store.
    vector_store = FaissVectorStore(
        embedding_service=embedding_service,
        storage_path="data/vector_store",
    )

    # Step 3: Load existing FAISS index.
    vector_store.load()

    # Step 4: Clean up previous test history.
    with SessionLocal() as db:
        storage = ConversationStorage(db)
        storage.clear_history(CONVERSATION_ID)

    # Step 5: Create first RAG service.
    rag_service_1 = RAGService(
        vector_store=vector_store,
        top_k=3,
    )

    # Step 6: Ask first question.
    response_1 = rag_service_1.query(
        question="How can I request a refund?",
        conversation_id=CONVERSATION_ID,
    )

    print("\nFirst response:")
    print(response_1.answer)

    # Step 7: Verify first turn was saved.
    with SessionLocal() as db:
        storage = ConversationStorage(db)
        history = storage.get_history(CONVERSATION_ID)

        assert len(history) == 2

    # Step 8: Create a fresh RAG service instance.
    rag_service_2 = RAGService(
        vector_store=vector_store,
        top_k=3,
    )

    # Step 9: Ask follow-up question.
    response_2 = rag_service_2.query(
        question="How long does it take?",
        conversation_id=CONVERSATION_ID,
    )

    print("\nFollow-up response:")
    print(response_2.answer)

    # Step 10: Verify all messages were persisted.
    with SessionLocal() as db:
        storage = ConversationStorage(db)
        history = storage.get_history(CONVERSATION_ID)

        assert len(history) == 4

        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"
        assert history[2]["role"] == "user"
        assert history[3]["role"] == "assistant"

        print("\nPersistent conversation history:")

        for message in history:
            print(
                f"{message['role']}: {message['content']}"
            )

        # Clean up test data.
        storage.clear_history(CONVERSATION_ID)

    print(
        "\nRAG persistent conversation integration test passed!"
    )


if __name__ == "__main__":
    test_rag_persistent_conversation()
