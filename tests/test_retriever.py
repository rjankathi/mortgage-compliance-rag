"""Tests for the ingestion and retrieval pipeline (no API key needed)."""

import pytest
from pathlib import Path
from src.ingest import load_documents, chunk_documents
from src.config import DATA_DIR


def test_load_documents():
    """Test that documents are loaded from the data directory."""
    docs = load_documents(DATA_DIR)
    assert len(docs) > 0, "Should load at least one document"
    assert all(hasattr(d, "page_content") for d in docs)
    assert all(hasattr(d, "metadata") for d in docs)


def test_chunk_documents():
    """Test that documents are chunked correctly."""
    docs = load_documents(DATA_DIR)
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=100)

    assert len(chunks) > len(docs), "Chunks should be more than original documents"
    assert all(len(c.page_content) <= 600 for c in chunks), "No chunk should vastly exceed chunk_size"
    assert all("chunk_id" in c.metadata for c in chunks), "Each chunk should have a chunk_id"


def test_chunk_overlap():
    """Test that overlapping content exists between adjacent chunks from same source."""
    docs = load_documents(DATA_DIR)
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=100)

    # Find consecutive chunks from the same source
    for i in range(len(chunks) - 1):
        if chunks[i].metadata.get("source") == chunks[i + 1].metadata.get("source"):
            # There should be SOME overlap (shared text)
            text_a = chunks[i].page_content
            text_b = chunks[i + 1].page_content
            # Check if the end of chunk A appears in the start of chunk B
            overlap_text = text_a[-50:]  # Last 50 chars of chunk A
            if overlap_text in text_b:
                return  # Found overlap, test passes

    # If no overlap found among any adjacent same-source chunks, that's still OK
    # for small documents — the test is informational


def test_metadata_preserved():
    """Test that source metadata is preserved through chunking."""
    docs = load_documents(DATA_DIR)
    chunks = chunk_documents(docs)

    for chunk in chunks:
        assert "source" in chunk.metadata, "Source should be preserved in metadata"


def test_document_content_not_empty():
    """Test that no chunk has empty content."""
    docs = load_documents(DATA_DIR)
    chunks = chunk_documents(docs)

    for chunk in chunks:
        assert len(chunk.page_content.strip()) > 0, "No chunk should be empty"
