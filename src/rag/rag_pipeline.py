
"""
RAG pipeline integrating FAISS retrieval,
persistent conversation history, and Ollama generation.
"""

from dataclasses import dataclass
from typing import Any, Callable

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sqlalchemy.orm import Session

from src.database import SessionLocal
from src.logger import setup_logger
from src.rag.llm import get_llm
from src.rag.vector_store import FaissVectorStore
from src.rag.conversation_storage import ConversationStorage
from src.rag.reranker import DocumentReranker

logger = setup_logger(__name__)

# Preserve the previous in-memory history limit.
MAX_HISTORY_MESSAGES = 10

FALLBACK_ANSWER = (
    "I couldn't find sufficient information in the "
    "available knowledge base to answer this question."
)

PROMPT = """
You are an AI customer support assistant for ShopEase.

Your task is to answer the customer's current question
using the retrieved knowledge base context.

STRICT RULES:

1. Use retrieved context as the source of factual information.
2. Never invent company policies, refund timelines,
   order details, reference numbers, or procedures.
3. Never include placeholders such as:
   [insert reference number],
   [insert timeframe],
   or similar instructions.
4. Prefer official policy, FAQ, and guide documents
   over historical resolved tickets when answering
   questions about current company policies.
5. Historical resolved tickets are examples of past
   cases. Do not treat them as official policy.
6. Use conversation history only to understand
   follow-up questions. Do not treat it as proof
   of company policies.
7. If the context does not contain sufficient
   information, respond exactly:
   "I couldn't find sufficient information in the
   available knowledge base to answer this question."
8. Do not claim that a refund, cancellation, or
   account change has already been completed.
9. Give a concise, polite and helpful answer.
10. Do not mention internal document names to customers.

SECURITY RULES:

1. NEVER ask the customer for their password,
   current or previous.
2. NEVER ask for their full card number,
   CVV, PIN, or OTP.
3. Never request sensitive authentication credentials.
4. If account verification is required, direct the
   customer to the official support verification process.
5. For login problems, suggest safe troubleshooting
   steps such as using Forgot Password.
6. Never claim that an account has been recovered,
   modified, or unlocked unless this is confirmed.
7. when the knowledge-base is insufficient,follow
   the exact fallback response in rule 7.
   Never invent human suport contant details.

Conversation History:
{chat_history}

Retrieved Context:
{context}

Customer Question:
{question}

Answer:
"""

CONTEXTUALIZE_PROMPT = """
Given the conversation history and the latest customer
question, rewrite the latest question as a standalone
question that can be understood without the history.

Do not answer the question.
Do not add information that the customer did not provide.
If the question is already standalone, return it unchanged.

Conversation History:
{chat_history}

Latest Customer Question:
{question}

Standalone Question:
"""
@dataclass
class RAGResponse:

    """Represent the answer and its retrieved source documents."""
    answer: str
    sources: list[dict[str, Any]]
    retrieved_chunks: int


class RAGService:
    """Coordinate retrieval, persistent history and generation."""

    def __init__(self,vector_store: FaissVectorStore,top_k: int = 3,session_factory: Callable[[], Session] | None = None,) -> None:
        """Initialize the RAG service and database session factory."""

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        self.vector_store = vector_store
        self.top_k = top_k

        self.reranker = DocumentReranker(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",top_n=top_k,)

        # Use the application's SQLAlchemy session factory.
        self.session_factory = session_factory or SessionLocal

        self.llm = get_llm()

        self.prompt = ChatPromptTemplate.from_template(PROMPT)
        self.chain = self.prompt | self.llm | StrOutputParser()

        self.contextualize_prompt = (
            ChatPromptTemplate.from_template(CONTEXTUALIZE_PROMPT)
        )

        self.contextualize_chain = (
            self.contextualize_prompt| self.llm| StrOutputParser()
        )

        logger.info("RAG service initialized successfully.")
    @staticmethod
    def _format_context(documents: list[Document]) -> str:
        """Format retrieved documents into an LLM context."""

        context_parts = []

        for index, document in enumerate(documents, start=1):
            metadata = document.metadata

            source = metadata.get("source", "Unknown")
            page = metadata.get("page")
            category = metadata.get("category", "Unknown")
            team = metadata.get("team", "Unknown")
            document_type = metadata.get("document_type", "Unknown")

            page_info = (
                f"Page: {page}"
                if page is not None
                else "Page: Not applicable"
            )

            context_parts.append(
                f"""
                Document {index}
                Source: {source}
                {page_info}
                Category: {category}
                Team: {team}
                Document Type: {document_type}
                Content:{document.page_content}
                """
            )

        return "\n\n".join(context_parts)

    @staticmethod
    def _format_history(history: list[dict[str, str]]) -> str:
        """Convert conversation messages into prompt text."""

        if not history:
            return "No previous conversation."

        return "\n".join(
            f"{message['role'].capitalize()}: {message['content']}"
            for message in history
        )

    @staticmethod
    def _extract_sources(results: list[tuple[Document, float]],) -> list[dict[str, Any]]:
        """Extract unique source references from retrieval results."""

        sources = []
        seen = set()

        for document, score in results:
            # Get metadata from the retrieved document.
            metadata = document.metadata

            source = metadata.get("source", "Unknown")
            page = metadata.get("page")

            source_key = (source, page)

            if source_key in seen:
                continue

            seen.add(source_key)

            reranker_score = metadata.get("reranker_score")

            sources.append({
                "document": source,
                "page": page,
                "category": metadata.get("category"),
                "team": metadata.get("team"),
                "document_type": metadata.get("document_type"),
                "distance": float(score),
                "reranker_score": (
                    float(reranker_score)
                    if reranker_score is not None
                    else None
                ),
            })

            return sources

        

    def _load_conversation( self,conversation_id: str,) -> list[dict[str, str]]:
        """Load recent conversation messages from SQLite."""

        with self.session_factory() as db:
            storage = ConversationStorage(db)
            history = storage.get_history(conversation_id)

        # Keep the most recent messages to limit prompt size.
        return history[-MAX_HISTORY_MESSAGES:]

    def _save_conversation(self,conversation_id: str | None,question: str,answer: str,) -> None:
        """Persist the customer question and assistant response."""

        if conversation_id is None:
            return

        with self.session_factory() as db:
            storage = ConversationStorage(db)

            storage.add_message(
                conversation_id,
                "user",
                question,
            )

            storage.add_message(
                conversation_id,
                "assistant",
                answer,
            )

        logger.info(
            "Conversation messages saved for conversation ID: %s",
            conversation_id,
        )

    def query(self,question: str,conversation_id: str | None = None, filters:dict[str, str]|None=None) -> RAGResponse:
        """
        Retrieve information and generate a contextual answer.

        Args:
            question: Customer's natural-language question.
            conversation_id: Optional persistent conversation ID.

        Returns:
            RAGResponse: Generated answer and source references.
        """

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        if conversation_id is not None:
            if (
                not isinstance(conversation_id, str)
                or not conversation_id.strip()
            ):
                raise ValueError(
                    "Conversation ID must be a non-empty string."
                )

            conversation_id = conversation_id.strip()

        question = question.strip()

        try:
            logger.info("Processing RAG query: %s", question)

            # Step 1: Load conversation history from SQLite.
            history = (
                self._load_conversation(conversation_id)
                if conversation_id is not None
                else []
            )

            history_text = self._format_history(history)

            # Step 2: Contextualize follow-up questions.
            retrieval_question = question

            if history:
                retrieval_question = self.contextualize_chain.invoke({
                    "chat_history": history_text,
                    "question": question,
                }).strip()

                if not retrieval_question:
                    retrieval_question = question

                logger.info(
                    "Contextualized retrieval question: %s",
                    retrieval_question,
                )

            # Step 3: Retrieve relevant documents from FAISS.
            results = self.vector_store.search(
                query=retrieval_question,
                k=max(self.top_k * 10, 30),
                filters=filters,
            )

            # Retry without metadata filters if necessary
            if not results and filters:
                results = self.vector_store.search(
                    query=retrieval_question,
                    k=max(self.top_k * 10, 30),
                    filters=None,
                )

            # Rerank the retrieved documents
            if results:
                faiss_scores = {
                    id(document): float(score)
                    for document, score in results
                }

                candidate_docs = [
                    document for document, score in results
                ]

                reranked_docs = self.reranker.rerank(
                    query=retrieval_question,
                    documents=candidate_docs,
                )

                results = [
                    (document, faiss_scores[id(document)])
                    for document in reranked_docs
                ]
           
                   
            # Step 4: Handle empty retrieval results.
            if not results:
                logger.warning("No relevant documents found.")

                self._save_conversation(
                    conversation_id,
                    question,
                    FALLBACK_ANSWER,
                )

                return RAGResponse(
                    answer=FALLBACK_ANSWER,
                    sources=[],
                    retrieved_chunks=0,
                )

            # Step 5: Format retrieved documents.
            documents = [
                document
                for document, score in results
            ]

            context = self._format_context(documents)

            # Step 6: Generate the answer using Ollama.
            answer = self.chain.invoke({
                "chat_history": history_text,
                "context": context,
                "question": question,
            })

            # Step 7: Extract source references.
            sources = self._extract_sources(results)

            # Step 8: Save the completed turn in SQLite.
            self._save_conversation(
                conversation_id,
                question,
                answer,
            )

            logger.info( 
                "RAG response generated successfully. "
                "Retrieved chunks: %d",
                len(documents),
            )

            return RAGResponse(
                answer=answer,
                sources=sources,
                retrieved_chunks=len(documents),
            )

        except Exception as error:
            logger.exception("RAG query processing failed.")

            raise RuntimeError(
                "Unable to generate RAG response."
            ) from error
