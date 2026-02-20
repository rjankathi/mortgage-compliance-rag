"""Vector embeddings generation and FAISS storage."""

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from src.config import GOOGLE_API_KEY, EMBEDDING_MODEL, FAISS_DIR


def get_embedding_function() -> GoogleGenerativeAIEmbeddings:
    """Create the embedding function using Google's embedding model."""
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )


def store_in_faiss(chunks: list[Document]) -> FAISS:
    """Embed document chunks and store in a FAISS index."""
    embedding_fn = get_embedding_function()

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_fn,
    )

    vectorstore.save_local(str(FAISS_DIR))
    print(f"Stored {len(chunks)} chunks in FAISS at {FAISS_DIR}")
    return vectorstore


def load_vectorstore() -> FAISS:
    """Load an existing FAISS index from disk."""
    embedding_fn = get_embedding_function()

    vectorstore = FAISS.load_local(
        str(FAISS_DIR),
        embedding_fn,
        allow_dangerous_deserialization=True,
    )

    print(f"Loaded FAISS index from {FAISS_DIR}")
    return vectorstore


if __name__ == "__main__":
    from src.ingest import ingest_pipeline

    chunks = ingest_pipeline()
    vectorstore = store_in_faiss(chunks)

    results = vectorstore.similarity_search("What is TRID?", k=3)
    print(f"\nTest search: 'What is TRID?'")
    for i, doc in enumerate(results):
        print(f"\nResult {i+1} ({doc.metadata.get('source', 'unknown')}):")
        print(doc.page_content[:200])
