"""
CONFIG — Central configuration for the RAG pipeline.

WHY THIS FILE EXISTS:
In any real AI project you need to manage settings like model names,
chunk sizes, and file paths in ONE place. If you hardcode them everywhere,
changing a setting means hunting through 10 files.

CONCEPT: Environment variables (.env) keep secrets (API keys) out of code.
python-dotenv loads them automatically.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ── Paths ──
PROJECT_ROOT = Path(__file__).parent.parent

# Load .env file using absolute path (Streamlit may run from a different cwd)
load_dotenv(PROJECT_ROOT / ".env")
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
FAISS_DIR = PROJECT_ROOT / "faiss_index"

# ── API Keys ──
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# ── Embedding Model ──
# Google's free embedding model. 768 dimensions, good quality, zero cost.
# Run: genai.list_models() to see what's available for YOUR API key.
EMBEDDING_MODEL = "models/gemini-embedding-001"

# ── LLM Model ──
# Gemini 2.5 Flash Lite — free tier with separate quota from 2.0-flash
# If rate-limited, try: "gemini-2.0-flash-lite" or "gemini-2.5-flash"
GENERATION_MODEL = "gemini-2.5-flash-lite"

# ── Chunking Settings ──
# CONCEPT: "Chunking" = splitting documents into smaller pieces for retrieval.
#
# WHY? LLMs have limited context windows. We can't feed a whole 200-page
# regulation document. Instead, we split it into chunks and only retrieve
# the most relevant ones.
#
# chunk_size: How many characters per chunk. 1000 is a good default —
#   small enough to be specific, large enough to contain full paragraphs.
# chunk_overlap: How many characters overlap between chunks. This ensures
#   we don't lose context at chunk boundaries (e.g., a sentence split in half).
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ── Retrieval Settings ──
# How many chunks to retrieve for each query
TOP_K = 5

# ── ChromaDB Settings ──
COLLECTION_NAME = "mortgage_compliance"
