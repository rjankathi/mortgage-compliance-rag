"""
EMBEDDINGS — Generate vector embeddings and store in FAISS.

=== WHAT YOU'RE LEARNING ===

1. WHAT ARE EMBEDDINGS?
   An embedding is a list of numbers (a "vector") that represents the MEANING
   of a piece of text. Similar texts have similar vectors.

   Example:
   "mortgage payment" → [0.12, -0.34, 0.56, ...] (768 numbers)
   "home loan installment" → [0.11, -0.33, 0.57, ...] (very similar!)
   "banana smoothie" → [-0.89, 0.44, -0.12, ...] (very different!)

   WHY? Because we can now find relevant chunks by "semantic similarity" —
   even if the query uses different words than the document.

2. EMBEDDING MODELS:
   - Google gemini-embedding-001: 3072 dimensions, free, great quality
   - OpenAI text-embedding-3-small: 1536 dim, $0.02/1M tokens, excellent
   - OpenAI text-embedding-3-large: 3072 dim, better but slower/pricier
   - Sentence-transformers (local): free, no API needed, decent quality

   INTERVIEW TALKING POINT:
   "I chose embedding dimensions based on the quality-cost-speed tradeoff.
   Higher dimensions improve recall slightly but increase storage and latency."

3. VECTOR DATABASES / INDEXES:
   A vector store holds embeddings and enables fast similarity search.

   FAISS (Facebook AI Similarity Search) — what we're using:
   - Created by Meta Research, the gold standard for vector search
   - Blazing fast — handles millions of vectors in memory
   - Supports multiple index types (Flat, IVF, HNSW, PQ)
   - Can persist to disk and reload
   - Used by many production systems internally

   OTHER OPTIONS (know for interviews):
   - ChromaDB: open source, simple API, good for prototyping
   - Pinecone: managed cloud service, scales easily, pay per use
   - pgvector: PostgreSQL extension, great if you already use Postgres
   - Weaviate: open source, supports hybrid search natively
   - Qdrant: Rust-based, very fast, good filtering

   TRADE-OFFS:
   FAISS = fastest/most battle-tested, ChromaDB = simplest API,
   Pinecone = managed/scalable, pgvector = integrates with existing DB

   INTERVIEW TALKING POINT:
   "I used FAISS with a flat L2 index for exact nearest neighbor search.
   For larger datasets, I'd switch to IVF (Inverted File Index) or HNSW
   for approximate search, trading a small accuracy loss for 10-100x speed."
"""

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from src.config import GOOGLE_API_KEY, EMBEDDING_MODEL, FAISS_DIR


def get_embedding_function() -> GoogleGenerativeAIEmbeddings:
    """
    Create the embedding function using Google's free embedding model.

    This function converts text → vector. We use it for:
    1. Storing document chunks (during ingestion)
    2. Converting user queries (during retrieval)
    """
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )


def store_in_faiss(chunks: list[Document]) -> FAISS:
    """
    Store document chunks as embeddings in FAISS.

    WHAT HAPPENS UNDER THE HOOD:
    1. Each chunk's text is sent to the embedding model
    2. The model returns a vector for each chunk
    3. FAISS builds an index for fast similarity search
    4. We save the index to disk so we don't re-embed every time

    INTERVIEW TALKING POINT:
    "FAISS uses flat L2 (Euclidean distance) index for exact search on
    small datasets. For millions of vectors, I'd use IVFFlat or HNSW
    for approximate nearest neighbor search in O(log n) time."
    """
    embedding_fn = get_embedding_function()

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_fn,
    )

    # Persist to disk
    vectorstore.save_local(str(FAISS_DIR))
    print(f"Stored {len(chunks)} chunks in FAISS at {FAISS_DIR}")
    return vectorstore


def load_vectorstore() -> FAISS:
    """
    Load an existing FAISS vectorstore from disk.
    Use this when the data has already been ingested.
    """
    embedding_fn = get_embedding_function()

    vectorstore = FAISS.load_local(
        str(FAISS_DIR),
        embedding_fn,
        allow_dangerous_deserialization=True,  # Required for loading pickled data
    )

    print(f"Loaded FAISS index from {FAISS_DIR}")
    return vectorstore


# ── Run standalone for testing ──
if __name__ == "__main__":
    from src.ingest import ingest_pipeline

    chunks = ingest_pipeline()
    vectorstore = store_in_faiss(chunks)

    # Quick test: search for something
    results = vectorstore.similarity_search("What is TRID?", k=3)
    print(f"\n--- Test Search: 'What is TRID?' ---")
    for i, doc in enumerate(results):
        print(f"\nResult {i+1} (source: {doc.metadata.get('source', 'unknown')}):")
        print(doc.page_content[:200])
