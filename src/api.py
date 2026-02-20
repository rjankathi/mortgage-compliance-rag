"""FastAPI endpoints for the mortgage compliance RAG system."""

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
    """Load the vectorstore and retriever on startup."""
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
    """Main RAG endpoint — question in, answer with citations out."""
    if retriever is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    docs = retriever.retrieve(request.question, k=request.top_k)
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


# Run with: uvicorn src.api:app --reload
