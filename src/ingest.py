"""Document loading and chunking pipeline."""

from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def load_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    """Load all .txt and .pdf files from the data directory."""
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
    """Split documents into chunks using recursive character splitting."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    print(f"  Average chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} chars")
    return chunks


def ingest_pipeline(data_dir: Path = DATA_DIR) -> list[Document]:
    """Full ingestion pipeline: load -> chunk -> return."""
    documents = load_documents(data_dir)
    chunks = chunk_documents(documents)
    return chunks


if __name__ == "__main__":
    chunks = ingest_pipeline()
    print(f"\nSample chunk (index 0):")
    print(f"Source: {chunks[0].metadata.get('source', 'unknown')}")
    print(f"Content: {chunks[0].page_content[:300]}...")
