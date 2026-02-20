"""RAG chain — generates answers with source citations using retrieved context."""

import json
from pydantic import BaseModel
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from src.config import GOOGLE_API_KEY, GENERATION_MODEL


class Source(BaseModel):
    document: str
    relevant_text: str


class RAGResponse(BaseModel):
    answer: str
    sources: list[Source]
    confidence: str


RAG_PROMPT_TEMPLATE = """You are a mortgage compliance expert assistant.
Answer the user's question using ONLY the provided context documents.

RULES:
1. Only use information from the provided context. Do NOT use your training data.
2. If the context doesn't contain enough information to answer, say: "I don't have enough information in the provided documents to answer this question."
3. Cite your sources: for each claim, reference the source document name.
4. Be specific — quote regulation sections, penalties, and timeframes when available.
5. Keep answers clear and concise, suitable for a lending professional.

CONTEXT DOCUMENTS:
{context}

USER QUESTION: {question}

Respond in this exact JSON format:
{{
    "answer": "Your detailed answer here with inline citations like [Source: document_name]",
    "sources": [
        {{"document": "document_name", "relevant_text": "brief quote from the document"}},
    ],
    "confidence": "high/medium/low"
}}
"""


def format_context(documents: list[Document]) -> str:
    """Format retrieved documents into a context string for the prompt."""
    context_parts = []
    for i, doc in enumerate(documents):
        source = doc.metadata.get("source", "unknown")
        source_name = source.split("/")[-1].split("\\")[-1]
        context_parts.append(
            f"--- Document {i+1}: {source_name} ---\n{doc.page_content}\n"
        )
    return "\n".join(context_parts)


def create_llm() -> ChatGoogleGenerativeAI:
    """Create the Gemini LLM instance."""
    return ChatGoogleGenerativeAI(
        model=GENERATION_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.1,
    )


def rag_query(question: str, retrieved_docs: list[Document]) -> dict:
    """
    Run the full RAG chain: format context -> build prompt -> call LLM -> parse response.
    """
    context = format_context(retrieved_docs)
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)

    llm = create_llm()
    response = llm.invoke(prompt)

    try:
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        return json.loads(content)
    except (json.JSONDecodeError, IndexError):
        return {
            "answer": response.content,
            "sources": [
                {
                    "document": doc.metadata.get("source", "unknown").split("/")[-1].split("\\")[-1],
                    "relevant_text": doc.page_content[:100],
                }
                for doc in retrieved_docs
            ],
            "confidence": "medium",
        }


if __name__ == "__main__":
    from src.ingest import ingest_pipeline
    from src.embeddings import store_in_faiss, load_vectorstore
    from src.retriever import HybridRetriever

    chunks = ingest_pipeline()
    try:
        vectorstore = load_vectorstore()
    except Exception:
        vectorstore = store_in_faiss(chunks)

    retriever = HybridRetriever(vectorstore, chunks)

    question = "What are the penalties for TRID violations?"
    print(f"Question: {question}\n")

    docs = retriever.retrieve(question, k=5)
    result = rag_query(question, docs)
    print(json.dumps(result, indent=2))
