
"""
Evaluate RAG retrieval performance.
"""

from typing import Sequence


class RetrievalEvaluator:
    """Calculate retrieval evaluation metrics."""

    @staticmethod
    def precision_at_k(retrieved_documents: Sequence[str],relevant_documents: set[str],k: int,) -> float:
        
        """Calculate Precision@K."""

        if k < 1:
            raise ValueError("k must be at least 1.")

        retrieved = list(retrieved_documents[:k])

        if not retrieved:
            return 0.0

        relevant_count = sum(1
            for document in retrieved
            if document in relevant_documents
        )

        return relevant_count / len(retrieved)

    @staticmethod
    def recall_at_k(retrieved_documents: Sequence[str],relevant_documents: set[str],k: int,) -> float:
        """Calculate Recall@K."""

        if k < 1:
            raise ValueError("k must be at least 1.")

        if not relevant_documents:
            return 0.0

        retrieved = set(retrieved_documents[:k])

        relevant_count = len(
            retrieved.intersection(relevant_documents)
        )

        return relevant_count / len(relevant_documents)

    @staticmethod
    def mean_reciprocal_rank(retrieved_documents: Sequence[str],relevant_documents: set[str],) -> float:
        """Calculate reciprocal rank of the first relevant result."""

        if not relevant_documents:
            return 0.0

        for rank, document in enumerate(
            retrieved_documents,
            start=1,
        ):
            if document in relevant_documents:
                return 1.0 / rank

        return 0.0
