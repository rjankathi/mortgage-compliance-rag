"""
CHAIN — RAG chain that answers questions with source citations.

=== WHAT YOU'RE LEARNING ===

1. WHAT IS A "CHAIN"?
   In LangChain, a "chain" is a sequence of steps that processes input
   and produces output. Our RAG chain:
   Query → Retrieve chunks → Format prompt → Send to LLM → Parse response

   This is the CORE of RAG — the "generation" part of
   "Retrieval-Augmented Generation."

2. PROMPT ENGINEERING FOR RAG:
   The prompt tells the LLM HOW to use the retrieved context.
   Key elements of a good RAG prompt:
   - System instruction: "You are a mortgage compliance expert"
   - Context injection: the retrieved chunks
   - Citation requirement: "cite the source for each claim"
   - Guardrail: "If the answer isn't in the context, say so"

   That last point is CRITICAL for regulated industries.
   Without it, the model will hallucinate and make up regulations.

   INTERVIEW TALKING POINT:
   "I enforce grounding by instructing the model to only answer from
   provided context and to explicitly state when information is not
   available. In mortgage compliance, a hallucinated regulation
   reference could lead to legal liability."

3. SOURCE CITATIONS:
   Every answer must cite which document and section the information
   came from. This is non-negotiable in regulated industries because:
   - Auditors need to verify AI outputs
   - Users need to trust the answers
   - Regulators require traceability

4. STRUCTURED OUTPUT (Pydantic):
   Instead of getting raw text, we define a schema for the response:
   - answer: the actual answer text
   - sources: list of cited sources
   - confidence: how confident the model is
   This makes the output parseable and reliable for downstream systems.
"""

from pydantic import BaseModel
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from src.config import GOOGLE_API_KEY, GENERATION_MODEL


# ── Structured Output Schema ──
class Source(BaseModel):
    document: str
    relevant_text: str


class RAGResponse(BaseModel):
    answer: str
    sources: list[Source]
    confidence: str  # "high", "medium", "low"


# ── RAG Prompt Template ──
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
        # Extract just the filename from the full path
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
        temperature=0.1,  # Low temperature = more factual, less creative
    )


def rag_query(question: str, retrieved_docs: list[Document]) -> dict:
    """
    Run the full RAG chain:
    1. Format retrieved documents into context
    2. Build the prompt
    3. Send to LLM
    4. Parse the response

    Returns a dict with answer, sources, and confidence.
    """
    # Step 1: Format context from retrieved documents
    context = format_context(retrieved_docs)

    # Step 2: Build the prompt
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)

    # Step 3: Send to LLM
    llm = create_llm()
    response = llm.invoke(prompt)

    # Step 4: Parse the response
    # Try to parse as JSON, fall back to raw text
    import json
    try:
        # The model should return JSON, but sometimes wraps it in markdown
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        parsed = json.loads(content)
        return parsed
    except (json.JSONDecodeError, IndexError):
        # Fallback: return raw text as answer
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


# ── Run standalone for testing ──
if __name__ == "__main__":
    from src.ingest import ingest_pipeline
    from src.embeddings import store_in_chroma, load_vectorstore
    from src.retriever import HybridRetriever
    import json

    # Setup
    chunks = ingest_pipeline()
    try:
        vectorstore = load_vectorstore()
        if vectorstore._collection.count() == 0:
            raise ValueError("Empty")
    except Exception:
        vectorstore = store_in_chroma(chunks)

    retriever = HybridRetriever(vectorstore, chunks)

    # Test query
    question = "What are the penalties for TRID violations?"
    print(f"Question: {question}\n")

    # Retrieve
    docs = retriever.retrieve(question, k=5)
    print(f"Retrieved {len(docs)} chunks\n")

    # Generate answer
    result = rag_query(question, docs)
    print(json.dumps(result, indent=2))
