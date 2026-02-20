"""
API — FastAPI endpoints for the RAG system.

=== WHAT YOU'RE LEARNING ===

1. WHY FastAPI?
   FastAPI is the go-to framework for Python AI APIs because:
   - Automatic OpenAPI docs (Swagger UI at /docs)
   - Built-in request validation with Pydantic
   - Async support for concurrent AI calls
   - Type hints → auto-generated documentation
   - Used by Netflix, Uber, Microsoft for ML services

   INTERVIEW TALKING POINT:
   "I chose FastAPI for the serving layer because it provides
   automatic API documentation, request validation via Pydantic,
   and native async support — critical when you're making
   concurrent calls to embedding models and LLMs."

2. API DESIGN FOR RAG:
   Our API has three endpoints:
   - POST /query — main RAG endpoint (question → answer with sources)
   - GET /health — health check (for load balancers and monitoring)
   - POST /ingest — trigger data ingestion (admin endpoint)

   In production, you'd also want:
   - Authentication (API keys or OAuth)
   - Rate limiting
   - Request logging
   - Response caching
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.ingest import ingest_pipeline
from src.embeddings import store_in_faiss, load_vectorstore
from src.retriever import HybridRetriever
from src.chain import rag_query

app = FastAPI(
    title="Mortgage Compliance RAG API",
    description="RAG-powered mortgage compliance Q&A with source citations",
    version="1.0.0",
)

# ── Global state ──
# In production, use dependency injection. For a learning project, this is fine.
retriever = None
chunks = None


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class SourceResponse(BaseModel):
    document: str
    relevant_text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    confidence: str


@app.on_event("startup")
async def startup():
    """Load the vectorstore and retriever when the API starts."""
    global retriever, chunks

    print("Loading RAG pipeline...")
    chunks = ingest_pipeline()

    try:
        vectorstore = load_vectorstore()
    except Exception:
        print("No existing vectorstore found. Creating new one...")
        vectorstore = store_in_faiss(chunks)

    retriever = HybridRetriever(vectorstore, chunks)
    print("RAG pipeline ready!")


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "chunks_loaded": len(chunks) if chunks else 0,
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Main RAG endpoint.
    Takes a question, retrieves relevant chunks, generates an answer with citations.
    """
    if retriever is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    # Retrieve relevant chunks
    docs = retriever.retrieve(request.question, k=request.top_k)

    # Generate answer with citations
    result = rag_query(request.question, docs)

    return QueryResponse(
        answer=result.get("answer", "Unable to generate answer"),
        sources=[
            SourceResponse(
                document=s.get("document", "unknown"),
                relevant_text=s.get("relevant_text", ""),
            )
            for s in result.get("sources", [])
        ],
        confidence=result.get("confidence", "low"),
    )


@app.post("/ingest")
async def ingest():
    """Re-ingest documents (admin endpoint)."""
    global retriever, chunks

    chunks = ingest_pipeline()
    vectorstore = store_in_faiss(chunks)
    retriever = HybridRetriever(vectorstore, chunks)

    return {"status": "success", "chunks_ingested": len(chunks)}


# ── Run with: uvicorn src.api:app --reload ──
