# Mortgage Compliance RAG System

RAG pipeline for mortgage regulation Q&A. Answers questions about TRID, RESPA, ECOA, and HMDA with source citations grounded in actual regulation text.

## Architecture

```
User Question
     │
     ▼
┌─────────────────────────────────────┐
│          HYBRID RETRIEVER           │
│  ┌──────────┐    ┌──────────────┐   │
│  │  FAISS   │    │    BM25      │   │
│  │  Vector  │    │   Keyword    │   │
│  │  Search  │    │   Search     │   │
│  └────┬─────┘    └──────┬───────┘   │
│       └──────┬──────────┘           │
│              ▼                      │
│    Reciprocal Rank Fusion           │
└──────────────┬──────────────────────┘
               │
               ▼
        Top-K Chunks + Metadata
               │
               ▼
┌─────────────────────────────────────┐
│           RAG CHAIN                 │
│  Context + Question → Gemini LLM   │
│  → Answer with Source Citations     │
└─────────────────────────────────────┘
```

## Demo

![Demo UI](docs/demo-ui.png)

![Demo Answer](docs/demo-answer.png)

## What it does

- **Document ingestion** — loads mortgage regulation docs, splits into chunks with overlap to preserve context
- **Vector embeddings** — FAISS index for semantic similarity search
- **Hybrid retrieval** — combines vector search (meaning) + BM25 (keywords) via Reciprocal Rank Fusion
- **RAG chain** — Gemini LLM generates grounded answers with source citations
- **FastAPI** REST endpoint + **Streamlit** demo UI

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | LangChain |
| LLM | Google Gemini 2.5 Flash Lite |
| Embeddings | Google gemini-embedding-001 |
| Vector Store | FAISS |
| Keyword Search | BM25 (rank_bm25) |
| API | FastAPI |
| UI | Streamlit |

## Quick Start

```bash
pip install -r requirements.txt

# Add your Gemini API key
cp .env.example .env
# Edit .env with your GOOGLE_API_KEY from https://aistudio.google.com/apikey

# Run the Streamlit demo
streamlit run src/app.py

# Or run the API server
uvicorn src.api:app --reload
# Swagger docs at http://localhost:8000/docs
```

## Project Structure

```
01-mortgage-rag/
├── src/
│   ├── config.py       # Central configuration
│   ├── ingest.py       # Document loading & chunking
│   ├── embeddings.py   # Embedding generation & FAISS storage
│   ├── retriever.py    # Hybrid retrieval (vector + BM25 + RRF)
│   ├── chain.py        # RAG chain with source citations
│   ├── api.py          # FastAPI endpoints
│   └── app.py          # Streamlit UI
├── data/               # Mortgage regulation documents
├── tests/
│   └── test_retriever.py
└── requirements.txt
```

## Sample Questions

- "What is the 3-day waiting period under TRID?"
- "What are the penalties for RESPA Section 8 violations?"
- "Can AI be used in credit decisions under ECOA?"
- "What data must be reported under HMDA?"
- "What DTI ratios are required for FHA loans?"
