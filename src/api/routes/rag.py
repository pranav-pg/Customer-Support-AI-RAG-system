"""
FastAPI routes for the RAG knowledge assistant.
"""

from functools import lru_cache
from fastapi import APIRouter, HTTPException
from src.api.schemas import RAGQueryRequest, RAGQueryResponse
from src.rag.embeddings import EmbeddingService
from src.rag.vector_store import FaissVectorStore
from src.rag.rag_pipeline import RAGService
from src.logger import setup_logger


logger = setup_logger(__name__)

router = APIRouter(
    prefix="/rag",
    tags=["RAG Knowledge Assistant"],
)


@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    """
    Initialize and cache the RAG service.

    Loads the existing embedding model and FAISS index.
    """
    embedding_service = EmbeddingService()

    vector_store = FaissVectorStore(embedding_service=embedding_service,
        storage_path="data/vector_store",
    )

    vector_store.load()

    return RAGService(vector_store=vector_store)


@router.post("/query", response_model=RAGQueryResponse)
def query_knowledge_base(request: RAGQueryRequest,):
    """
    Answer a customer question using the knowledge base.
    """
    try:
        rag_service = get_rag_service()

        result = rag_service.query(
            question=request.question,
            conversation_id=request.conversation_id,
            # filters={key:value
            #     for key, value in {
            #         "category":request.category,
            #         "team":request.team,
            #         "document_type":request.document_type,
            #     }.items()
            #     if value is  not None
            # },
        )

        return RAGQueryResponse(
            answer=result.answer,
            conversation_id=request.conversation_id,
            sources=result.sources,
            retrieved_chunks=result.retrieved_chunks,
        )

    except ValueError as error:
        raise HTTPException(status_code=400,detail=str(error),) from error

    except Exception as error:
        logger.exception("RAG API request failed.")

        raise HTTPException(status_code=500,detail="Unable to process the knowledge assistant request.",) from error