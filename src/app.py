"""Streamlit demo UI for the mortgage compliance RAG system."""

import streamlit as st
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingest import ingest_pipeline
from src.embeddings import store_in_faiss, load_vectorstore
from src.retriever import HybridRetriever
from src.chain import rag_query

st.set_page_config(
    page_title="Mortgage Compliance RAG",
    page_icon="🏠",
    layout="wide",
)

st.markdown("""
<style>
    .source-card {
        background: #f0f4ff;
        border-left: 4px solid #1a73e8;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin: 8px 0;
        font-size: 0.9rem;
    }
    .confidence-high { color: #137333; font-weight: bold; }
    .confidence-medium { color: #b06000; font-weight: bold; }
    .confidence-low { color: #c5221f; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_rag_pipeline():
    """Load the RAG pipeline (cached so it only runs once)."""
    with st.spinner("Loading mortgage compliance documents..."):
        chunks = ingest_pipeline()

    with st.spinner("Setting up vector store..."):
        try:
            vectorstore = load_vectorstore()
        except Exception:
            vectorstore = store_in_faiss(chunks)

    retriever = HybridRetriever(vectorstore, chunks)
    return retriever, chunks


st.title("🏠 Mortgage Compliance RAG System")
st.markdown("*AI-powered Q&A for TRID, RESPA, ECOA, and HMDA regulations — with source citations*")
st.divider()

retriever, chunks = load_rag_pipeline()

# Sidebar
with st.sidebar:
    st.header("📊 System Info")
    st.metric("Documents Loaded", len(set(c.metadata.get("source", "") for c in chunks)))
    st.metric("Total Chunks", len(chunks))
    st.divider()

    st.header("⚙️ Settings")
    top_k = st.slider("Chunks to retrieve", min_value=1, max_value=10, value=5)
    show_chunks = st.checkbox("Show retrieved chunks", value=False)

    st.divider()
    st.header("💡 Sample Questions")
    sample_questions = [
        "What is the 3-day waiting period under TRID?",
        "What are the penalties for RESPA Section 8 violations?",
        "Can AI be used in credit decisions under ECOA?",
        "What data must be reported under HMDA?",
        "What is the difference between a Loan Estimate and Closing Disclosure?",
        "What are the escrow account limits under RESPA?",
        "What DTI ratios are required for FHA loans?",
    ]
    for q in sample_questions:
        if st.button(q, key=q, use_container_width=True):
            st.session_state["question"] = q

# Main interface
question = st.text_input(
    "Ask a mortgage compliance question:",
    value=st.session_state.get("question", ""),
    placeholder="e.g., What are the TRID tolerance levels for closing costs?",
)

if question:
    with st.spinner("Searching regulations and generating answer..."):
        start_time = time.time()
        docs = retriever.retrieve(question, k=top_k)
        result = rag_query(question, docs)
        elapsed = time.time() - start_time

    st.subheader("📝 Answer")
    confidence = result.get("confidence", "medium")
    st.markdown(
        f"**Confidence:** <span class='confidence-{confidence}'>{confidence.upper()}</span>",
        unsafe_allow_html=True,
    )
    st.markdown(result.get("answer", "No answer generated"))

    st.subheader("📚 Sources")
    sources = result.get("sources", [])
    if sources:
        for source in sources:
            doc_name = source.get("document", "unknown")
            relevant = source.get("relevant_text", "")
            st.markdown(
                f'<div class="source-card"><strong>{doc_name}</strong><br>{relevant}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("No sources cited")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Response Time", f"{elapsed:.1f}s")
    with col2:
        st.metric("Chunks Retrieved", len(docs))
    with col3:
        both = sum(1 for d in docs if len(d.metadata.get("retrieval_sources", [])) > 1)
        st.metric("Hybrid Matches", both)

    if show_chunks:
        st.subheader("🔍 Retrieved Chunks")
        for i, doc in enumerate(docs):
            source_name = doc.metadata.get("source", "unknown").split("/")[-1].split("\\")[-1]
            rrf_score = doc.metadata.get("rrf_score", 0)
            retrieval_sources = doc.metadata.get("retrieval_sources", [])
            with st.expander(f"Chunk {i+1}: {source_name} (RRF: {rrf_score}, via: {retrieval_sources})"):
                st.text(doc.page_content)
