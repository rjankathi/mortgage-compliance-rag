# Mortgage Compliance RAG System

A production-style RAG (Retrieval-Augmented Generation) pipeline for mortgage compliance Q&A. Ask questions about TRID, RESPA, ECOA, and HMDA regulations and get AI-generated answers with source citations.

## What I Built

- **PDF/Document ingestion** with recursive text chunking
- **Vector embeddings** stored in ChromaDB
- **Hybrid retrieval** combining dense vector search + BM25 keyword search via Reciprocal Rank Fusion
- **RAG chain** with Gemini LLM that generates answers grounded in source documents
- **Source citations** — every answer references the specific regulation
- **FastAPI** REST endpoint for programmatic access
- **Streamlit** demo UI for interactive Q&A

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.12 |
| Framework | LangChain |
| LLM | Google Gemini 2.0 Flash (free) |
| Embeddings | Google text-embedding-004 (free) |
| Vector Store | ChromaDB |
| Keyword Search | BM25 (rank_bm25) |
| API | FastAPI |
| UI | Streamlit |

## Architecture

```
User Question
     │
     ▼
┌─────────────────────────────────────┐
│          HYBRID RETRIEVER           │
│  ┌──────────┐    ┌──────────────┐   │
│  │  Vector   │    │    BM25      │   │
│  │  Search   │    │   Keyword    │   │
│  │ (ChromaDB)│    │   Search     │   │
│  └────┬─────┘    └──────┬───────┘   │
│       │                 │           │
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

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Get your free Gemini API key
#    Go to: https://aistudio.google.com/apikey
#    Copy the key

# 3. Create .env file
cp .env.example .env
# Edit .env and paste your GOOGLE_API_KEY

# 4. Run the Streamlit demo
streamlit run src/app.py

# OR run the FastAPI server
uvicorn src.api:app --reload
# Then visit http://localhost:8000/docs for Swagger UI
```

## Key Concepts Learned

- **Chunking strategies**: recursive text splitting preserves paragraph boundaries
- **Embeddings**: converting text to vectors for semantic similarity search
- **Vector databases**: ChromaDB for storing and querying embeddings
- **Hybrid retrieval**: combining vector (semantic) + BM25 (keyword) for better precision
- **Reciprocal Rank Fusion**: merging ranked results from multiple retrievers
- **RAG prompting**: grounding LLM responses in retrieved context with citation enforcement
- **Structured output**: using JSON schemas for parseable AI responses

## Sample Questions

- "What is the 3-day waiting period under TRID?"
- "What are the penalties for RESPA Section 8 violations?"
- "Can AI be used in credit decisions under ECOA?"
- "What data must be reported under HMDA?"
- "What DTI ratios are required for FHA loans?"

## Project Structure

```
01-mortgage-rag/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── src/
│   ├── config.py       # Central configuration
│   ├── ingest.py       # Document loading & chunking
│   ├── embeddings.py   # Embedding generation & ChromaDB
│   ├── retriever.py    # Hybrid retrieval (vector + BM25)
│   ├── chain.py        # RAG chain with source citations
│   ├── api.py          # FastAPI endpoints
│   └── app.py          # Streamlit demo UI
├── data/               # Mortgage regulation documents
├── chroma_db/          # ChromaDB persistence (gitignored)
└── tests/
    └── test_retriever.py
```

## Part of My AI Engineering Portfolio

This is Project 1 of 5 in my Gen AI & Agentic AI learning roadmap:
1. **Mortgage Compliance RAG System** (this project)
2. Multi-Agent Loan Processor (LangGraph)
3. LLMOps Dashboard
4. AI Governance & Safety Layer
5. Full-Stack AI Lending Assistant
