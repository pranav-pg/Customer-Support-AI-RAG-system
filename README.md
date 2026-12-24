# AI-Powered Customer Support Ticket Management & RAG System

An end-to-end customer support platform combining a **FastAPI** backend, **SQLite/SQLAlchemy** persistence, **machine learning** ticket triage (category, priority, sentiment, intent, duplicate detection, and agent routing), a **FAISS + Cross-Encoder + Ollama RAG** knowledge assistant, and two **Streamlit** web apps (an **Agent Support Dashboard** and a **Customer Support Portal**).


## Key Features

### 1. REST API & Role-Based Authentication (`src/main.py`, `src/auth.py`)
- **JWT Authentication (`HS256`)** with separate token scopes for **customers** and **support agents** (`pwdlib` password hashing, 60-minute token expiry).
- **Administrator-protected agent provisioning** via the `X-Admin-Key` header.
- **Ticket lifecycle management**: create tickets, list/inspect tickets, update ticket status (`open`, `in_progress`, `pending`, `resolved`, `closed`), and audit every change in `ticket_status_history`.
- **Ticket conversations**: customer/agent message threads stored per ticket (`customer_interactions`).
- **Analytics summary**: ticket counts by status, priority, category, sentiment, daily creation trends, resolution rate, and per-agent workload/resolution metrics.

### 2. ML Ticket Intelligence (`src/ml/`)
Running `POST /tickets/{ticket_id}/analyze` executes a full triage pipeline and stores outputs in `ai_predictions`:
- **Category Classification** (`src/ml/ticket_classifier.py`, `models/best_ticket_classifier.pkl`): TF-IDF + classifier predicting support category with confidence.
- **Sentiment Analysis** (`src/ml/sentiment_analyzer.py`, `models/distilbert_sentiment_final/`): fine-tuned DistilBERT sequence classifier.
- **Intent Recognition** (`src/ml/intent_classifier.py`, `models/intent_svm/`): SVM + TF-IDF + label encoder.
- **Priority Prediction** (`src/ml/priority.py`, `models/ticket_priority_model.pkl`): trained pipeline predicting `Low`, `Medium`, `High`, or `Critical`.
- **Duplicate & Resolved-Ticket Detection** (`src/ml/duplicate_detector.py`): TF-IDF cosine similarity against existing tickets (`threshold=0.70`) and resolved tickets (`threshold=0.50`).
- **Automated Team & Agent Routing** (`src/ml/ticket_classifier.py`): maps predicted category to a support team and selects the least-loaded active agent.
- **AI Suggested Reply**: queries the RAG pipeline with the ticket description and returns a suggested draft response plus knowledge-base sources.

### 3. RAG Knowledge Assistant (`src/rag/`)
- **Document Ingestion** (`loader.py`, `cleaner.py`, `splitter.py`): loads `.pdf`, `.txt`, and `.docx` files from `data/knowledge_base/`, attaches metadata (`category`, `team`, `document_type`), and splits text using `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=100`).
- **Semantic Indexing & Retrieval** (`embeddings.py`, `vector_store.py`): embeds chunks with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) into a persistent **FAISS** index (`data/vector_store/`) with optional metadata filtering (`category`, `team`, `document_type`).
- **Cross-Encoder Reranking** (`reranker.py`): reranks candidate chunks using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Local LLM Generation** (`llm.py`, `rag_pipeline.py`): uses **Ollama** (`llama3.2:3b` via `langchain-ollama`) with strict context-grounding rules and follow-up question contextualization.
- **Persistent Conversation Memory** (`conversation_storage.py`): stores multi-turn RAG chat history in SQLite (`conversation_messages`, keeping the latest 10 messages).

### 4. Web Interfaces
- **Agent Support Dashboard (`dashboard/app.py`)**: Streamlit workspace for authenticated agents with **Overview**, **Ticket Analytics**, **Ticket Management**, and **AI Insights** views.
- **Customer Support Portal (`customer_portal/app.py`)**: Streamlit portal where customers register/sign in, submit tickets, track status/priority/category, and message support agents.

---

## Project Structure

```text
Customer Support/
├── customer_portal/
│   └── app.py                  # Customer-facing Streamlit portal
├── dashboard/
│   ├── api_client.py           # HTTP client for the FastAPI backend
│   └── app.py                  # Agent-facing Streamlit intelligence dashboard
├── data/
│   ├── knowledge_base/         # Source FAQs, policies, guides, troubleshooting docs
│   ├── raw/                    # Raw CSV datasets (train/val/test/tickets)
│   └── vector_store/           # Persisted FAISS index (index.faiss, index.pkl)
├── database/
│   └── AI customer_support.db  # SQLite database (auto-created by SQLAlchemy)
├── logs/
│   └── application.log         # File + console application logs
├── models/                     # Trained ML & NLP model artifacts
│   ├── best_ticket_classifier.pkl
│   ├── ticket_priority_model.pkl
│   ├── distilbert_sentiment_final/
│   └── intent_svm/
├── notebooks/                  # Training & EDA notebooks
├── src/
│   ├── api/
│   │   ├── routes/             # FastAPI routers (agents, analytics, customers, database_test, health, interactions, rag, tickets)
│   │   └── schemas.py          # Pydantic request/response schemas
│   ├── ml/                     # Ticket classification, sentiment, intent, priority, duplicate detection
│   ├── rag/                    # Loader, cleaner, splitter, embeddings, FAISS store, reranker, LLM, RAG pipeline
│   ├── auth.py                 # Password hashing & JWT authentication
│   ├── config.py               # Pydantic settings (src.config.settings)
│   ├── database.py             # SQLAlchemy engine & SessionLocal
│   ├── logger.py               # Logging setup
│   ├── main.py                 # FastAPI application entrypoint
│   └── models.py               # SQLAlchemy ORM models
├── tests/                      # Unit & integration test scripts
├── .env                        # Environment variables (ignored by git)
└── requirements.txt            # Python dependencies
```

---

## Prerequisites

- **Python 3.12** (virtual environment in `venv/`)
- **Ollama** installed and running locally with the `llama3.2:3b` model pulled:
  ```powershell
  ollama pull llama3.2:3b
  ```

---

## Setup & Configuration

1. **Create and activate the virtual environment** (Windows PowerShell):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure `.env`** in the project root (`C:\Customer Support\.env`):
   ```env
   JWT_SECRET_KEY=your-secret-key-here
   AGENT_ADMIN_KEY=your-admin-provisioning-key
   API_BASE_URL=http://127.0.0.1:8000
   ```
   - `JWT_SECRET_KEY` *(required)*: secret used to sign customer and agent JWTs in `src/auth.py`.
   - `AGENT_ADMIN_KEY` *(required to create agents)*: checked against the `X-Admin-Key` header on `POST /agents/`.
   - `API_BASE_URL` *(optional)*: backend URL used by `dashboard/` and `customer_portal/` (defaults to `http://127.0.0.1:8000`).


---

## Running the Application

Run all commands from the project root (`C:\Customer Support`) with `venv` activated.

### 1. Start the FastAPI Backend
```powershell
uvicorn src.main:app --reload
```
- API root: `http://127.0.0.1:8000/`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 2. Start the Agent Support Dashboard
Set `PYTHONPATH` to the project root so Streamlit can resolve `dashboard.*` and `src.*` imports:
```powershell
$env:PYTHONPATH = "."; streamlit run dashboard/app.py
```

### 3. Start the Customer Support Portal
```powershell
streamlit run customer_portal/app.py --server.port 8502
```

---

## Main API Endpoints

| Group | Method & Path | Description |
| :--- | :--- | :--- |
| **Health** | `GET /health/` | Service health check |
| | `GET /database/health` | SQLite connectivity check (`SELECT 1`) |
| **Customers** | `POST /customers/` | Register a customer account |
| | `POST /customers/login` | Authenticate customer & return JWT |
| | `GET /customers/{customer_id}` | Get customer details |
| | `GET /customers/{customer_id}/tickets` | List tickets for the authenticated customer |
| **Agents** | `POST /agents/` | Provision an agent (requires `X-Admin-Key` header) |
| | `POST /agents/login` | Authenticate agent & return JWT |
| | `GET /agents/`, `GET /agents/{agent_id}` | List/get agents (agent auth required) |
| **Tickets** | `POST /tickets/` | Create a support ticket (customer auth required) |
| | `GET /tickets/` | List all tickets |
| | `GET /tickets/{ticket_id}` | Get ticket details (customer auth required) |
| | `PATCH /tickets/{ticket_id}/status` | Update status & append status history |
| | `GET /tickets/{ticket_id}/history` | Get ticket status history (customer auth required) |
| | `POST /tickets/{ticket_id}/analyze` | Run ML triage, agent routing, duplicate check & RAG reply |
| **Interactions** | `POST /tickets/{ticket_id}/interactions` | Send a customer message on a ticket |
| | `GET /tickets/{ticket_id}/interactions` | Retrieve ticket messages |
| **RAG** | `POST /rag/query` | Query knowledge base (supports `conversation_id` & metadata filters) |
| **Analytics** | `GET /analytics/summary` | Aggregated ticket, sentiment, trend & agent metrics |

---

## Running Tests

Execute test modules from the project root with `python -m`:

```powershell
python -m tests.test_setup
python -m tests.test_database
python -m tests.test_classifier
python -m tests.evaluate_priority_model
python -m tests.test_rag_metadata_filter
```
