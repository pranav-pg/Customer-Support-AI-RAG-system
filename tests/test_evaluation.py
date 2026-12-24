
from src.rag.evaluation import RetrievalEvaluator


def test_retrieval_evaluation() -> None:

    evaluator = RetrievalEvaluator()

    # Simulated FAISS retrieval results.
    retrieved_documents = [
        "refund_faq.txt",
        "payment_guide.txt",
        "shipping_policy.txt",
    ]

    # Expected relevant document.
    relevant_documents = {
        "refund_faq.txt"
    }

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

    print("Precision@3:", precision)
    print("Recall@3:", recall)
    print("MRR:", mrr)

    assert precision == 1 / 3
    assert recall == 1.0
    assert mrr == 1.0

    print("Retrieval evaluation test passed.")


if __name__ == "__main__":
    test_retrieval_evaluation()
