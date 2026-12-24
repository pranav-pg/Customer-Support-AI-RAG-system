from src.rag.embeddings import EmbeddingService
from src.rag.vector_store import FaissVectorStore


def test_rag_metadata_filters():
    embedding_service = EmbeddingService()

    vector_store = FaissVectorStore(
        embedding_service=embedding_service,
        storage_path="data/vector_store",
    )

    vector_store.load()

    test_cases = [
        {
            "query": "How do I request a refund?",
            "filters": {
                "category": "Refund request",
                "team": "Billing Team",
            },
        },
        {
            "query": "My mobile application keeps crashing.",
            "filters": {
                "category": "Technical issue",
                "team": "Technical Support",
            },
        },
        {
            "query": "What is the product warranty?",
            "filters": {
                "category": "Product inquiry",
                "team": "Product Support",
            },
        },
        {
            "query": "What are the customer support working hours?",
            "filters": {
                "category": "Billing inquiry",
            },
        },
    ]

    for case in test_cases:
        results = vector_store.search(
            query=case["query"],
            k=3,
            filters=case["filters"],
        )

        print("\nQuery:", case["query"])
        print("Retrieved chunks:", len(results))

        for document, score in results:
            print({
                "source": document.metadata.get("source"),
                "category": document.metadata.get("category"),
                "team": document.metadata.get("team"),
                "document_type": document.metadata.get("document_type"),
                "distance": float(score),
            })

        assert results, f"No results for: {case['query']}"

        for document, _ in results:
            for key, expected in case["filters"].items():
                actual = document.metadata.get(key)

                if key == "category" and actual == "all":
                    continue

                if key == "team" and actual == "General Support":
                    continue

                assert actual == expected, (
                    f"Unexpected {key}: {actual}; expected {expected}"
                )


if __name__ == "__main__":
    test_rag_metadata_filters()