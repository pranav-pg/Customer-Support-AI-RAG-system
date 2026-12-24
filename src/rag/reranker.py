
"""Cross-encoder reranking for customer-support RAG."""

from sentence_transformers import CrossEncoder


class DocumentReranker:
    """Rerank retrieved documents using a cross-encoder."""

    def __init__( self,model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",top_n: int = 3,):
        self.model_name = model_name
        self.top_n = top_n

        # Load the pretrained cross-encoder.
        self.model = CrossEncoder(
            model_name,
            max_length=512,
        )

    def rerank(self, query: str, documents: list, top_n: int | None = None):
        """Rank documents according to their relevance to the query."""

        if not query or not query.strip():
            return []

        if not documents:
            return []

        pairs = [
            (query, document.page_content)
            for document in documents
        ]

        scores = self.model.predict(pairs)

        ranked_documents = sorted(
            zip(documents, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        limit = top_n if top_n is not None else self.top_n

        results = []

        for document, score in ranked_documents[:limit]:
            document.metadata["reranker_score"] = float(score)
            results.append(document)

        return results
