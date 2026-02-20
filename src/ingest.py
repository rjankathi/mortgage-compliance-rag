"""
INGEST — Document loading and chunking.

=== WHAT YOU'RE LEARNING ===

1. DOCUMENT LOADING:
   Real RAG systems need to handle many file types (PDF, TXT, DOCX, HTML).
   LangChain provides "loaders" for each type. We use:
   - TextLoader for .txt files
   - PyPDFLoader for .pdf files
   Each loader returns a list of "Document" objects with:
   - page_content: the actual text
   - metadata: source file, page number, etc.

2. TEXT CHUNKING:
   After loading, we split documents into smaller chunks. Why?
   - LLMs have token limits (can't process 200 pages at once)
   - Smaller chunks = more precise retrieval
   - The right chunk = the right answer

   RecursiveCharacterTextSplitter is the most popular strategy:
   - It tries to split on natural boundaries: paragraphs > sentences > words
   - "Recursive" because it tries the biggest separator first, then falls back
   - chunk_size controls the max characters per chunk
   - chunk_overlap ensures context isn't lost at boundaries

   OTHER STRATEGIES (know these for interviews):
   - FixedSizeChunker: splits every N characters (simple but cuts mid-sentence)
   - SemanticChunker: uses embeddings to detect topic changes (smart but slow)
   - MarkdownChunker: splits on headers (great for structured docs)
"""

from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def load_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    """
    Load all documents from the data directory.
    Supports .txt and .pdf files.
    Returns a list of LangChain Document objects.
    """
    documents = []

    for file_path in data_dir.iterdir():
        if file_path.suffix == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
            documents.extend(loader.load())
        elif file_path.suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))
            documents.extend(loader.load())

    print(f"Loaded {len(documents)} documents from {data_dir}")
    return documents


def chunk_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """
    Split documents into smaller chunks for retrieval.

    INTERVIEW TALKING POINT:
    "I use RecursiveCharacterTextSplitter because it respects natural
    text boundaries — it splits on double newlines first, then single
    newlines, then sentences, then words. This preserves paragraph
    structure and keeps related information together."
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # These are the separators tried IN ORDER (biggest first):
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    # Add chunk index to metadata (useful for debugging and citations)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    print(f"  Average chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} chars")
    return chunks


def ingest_pipeline(data_dir: Path = DATA_DIR) -> list[Document]:
    """
    Full ingestion pipeline: load → chunk → return.
    This is the entry point for the ingestion step.
    """
    documents = load_documents(data_dir)
    chunks = chunk_documents(documents)
    return chunks


# ── Run standalone for testing ──
if __name__ == "__main__":
    chunks = ingest_pipeline()
    print(f"\n--- Sample Chunk (index 0) ---")
    print(f"Source: {chunks[0].metadata.get('source', 'unknown')}")
    print(f"Content: {chunks[0].page_content[:300]}...")
