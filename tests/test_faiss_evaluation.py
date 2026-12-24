
from src.rag.embeddings import EmbeddingService
from src.rag.vector_store import FaissVectorStore
from src.rag.evaluation import RetrievalEvaluator


def test_faiss_evaluation() -> None:

    embedding_service = EmbeddingService()

    vector_store = FaissVectorStore(
        embedding_service=embedding_service
    )

    vector_store.load()

    evaluator = RetrievalEvaluator()

    evaluation_dataset = [
        {
            "question": "How can I request a refund?",
            "relevant_documents": {"refund_faq.txt"},
        },
        {
            "question": "How long does a refund take?",
            "relevant_documents": {"refund_faq.txt"},
        },
        {
            "question": "How can I update my payment details?",
            "relevant_documents": {"payment_guide.txt"},
        },
    ]

    precision_scores = []
    recall_scores = []
    mrr_scores = []

    for item in evaluation_dataset:

        results = vector_store.search(
            query=item["question"],
            k=3,
        )

        retrieved_documents = [
            document.metadata.get("source", "Unknown")
            .replace("\\", "/")
            .split("/")[-1]
            for document, score in results
        ]

        relevant_documents = item["relevant_documents"]

        precision = evaluator.precision_at_k(
            retrieved_documents,
            relevant_documents,
            k=3,
        )

        recall = evaluator.recall_at_k(
            retrieved_documents,
            relevant_documents,
            k=3,
        )

        mrr = evaluator.mean_reciprocal_rank(
            retrieved_documents,
            relevant_documents,
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        mrr_scores.append(mrr)

        print("\nQuestion:", item["question"])
        print("Retrieved:", retrieved_documents)
        print("Precision@3:", precision)
        print("Recall@3:", recall)
        print("MRR:", mrr)

    print("\nAverage Evaluation Results")

    print(
        "Average Precision@3:",
        sum(precision_scores) / len(precision_scores),
    )

    print(
        "Average Recall@3:",
        sum(recall_scores) / len(recall_scores),
    )

    print(
        "Average MRR:",
        sum(mrr_scores) / len(mrr_scores),
    )


if __name__ == "__main__":
    test_faiss_evaluation()
