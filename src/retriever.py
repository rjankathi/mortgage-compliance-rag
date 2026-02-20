"""
RETRIEVER — Hybrid retrieval combining vector search + BM25 keyword search.

=== WHAT YOU'RE LEARNING ===

1. WHY HYBRID RETRIEVAL?
   Vector search (dense retrieval) is great at understanding MEANING:
   - Query: "home loan payment schedule" → finds "mortgage amortization"
   - It understands synonyms and paraphrases

   But it can MISS exact keyword matches:
   - Query: "TRID Section 5" → might not rank the exact section highly
   - Query: "12 CFR Part 1026" → specific regulation numbers need exact match

   BM25 (sparse retrieval) is the opposite:
   - Great at exact keyword matching
   - The classic search algorithm (used by Google before neural search)
   - Fast, no ML model needed

   HYBRID = Vector + BM25 → best of both worlds.

   INTERVIEW TALKING POINT:
   "I implemented hybrid retrieval because vector search alone misses
   exact terminology matches — critical in mortgage compliance where
   specific regulation section numbers and legal terms matter.
   Combining dense and sparse retrieval improved our precision significantly."

2. HOW HYBRID WORKS:
   - Run BOTH searches on the same query
   - Each returns ranked results with scores
   - Combine using Reciprocal Rank Fusion (RRF):
     score = sum(1 / (k + rank)) for each retriever
   - This rewards documents that appear in BOTH result sets

3. RECIPROCAL RANK FUSION (RRF):
   A simple but effective way to merge ranked lists.
   If a document is rank 1 in vector search and rank 3 in BM25:
   RRF score = 1/(60+1) + 1/(60+3) = 0.0164 + 0.0159 = 0.0323

   The constant k=60 is standard (reduces the impact of high ranks).
"""

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from src.config import TOP_K


class HybridRetriever:
    """
    Combines FAISS vector search with BM25 keyword search
    using Reciprocal Rank Fusion.
    """

    def __init__(self, vectorstore: FAISS, documents: list[Document]):
        """
        Args:
            vectorstore: FAISS vectorstore (for dense/vector search)
            documents: Original document chunks (for BM25 sparse search)
        """
        self.vectorstore = vectorstore
        self.documents = documents

        # Build BM25 index from document texts
        # BM25 needs tokenized text (list of words per document)
        tokenized_docs = [doc.page_content.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)

    def _vector_search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """Dense retrieval using FAISS embeddings."""
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return results

    def _bm25_search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """Sparse retrieval using BM25 keyword matching."""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices sorted by score (descending)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        results = [(self.documents[i], scores[i]) for i in top_indices if scores[i] > 0]
        return results

    def retrieve(self, query: str, k: int = TOP_K) -> list[Document]:
        """
        Hybrid retrieval using Reciprocal Rank Fusion (RRF).

        Steps:
        1. Get top-k results from vector search
        2. Get top-k results from BM25 search
        3. Merge using RRF scoring
        4. Return top-k from merged results
        """
        rrf_k = 60  # Standard RRF constant

        # Run both searches (in production, you'd do this in parallel)
        vector_results = self._vector_search(query, k=k * 2)
        bm25_results = self._bm25_search(query, k=k * 2)

        # Build RRF scores
        # Key: chunk_id → {document, rrf_score}
        doc_scores: dict[int, dict] = {}

        # Score vector results
        for rank, (doc, _score) in enumerate(vector_results):
            chunk_id = doc.metadata.get("chunk_id", id(doc))
            if chunk_id not in doc_scores:
                doc_scores[chunk_id] = {"doc": doc, "score": 0.0, "sources": []}
            doc_scores[chunk_id]["score"] += 1.0 / (rrf_k + rank + 1)
            doc_scores[chunk_id]["sources"].append("vector")

        # Score BM25 results
        for rank, (doc, _score) in enumerate(bm25_results):
            chunk_id = doc.metadata.get("chunk_id", id(doc))
            if chunk_id not in doc_scores:
                doc_scores[chunk_id] = {"doc": doc, "score": 0.0, "sources": []}
            doc_scores[chunk_id]["score"] += 1.0 / (rrf_k + rank + 1)
            doc_scores[chunk_id]["sources"].append("bm25")

        # Sort by RRF score and return top-k
        sorted_results = sorted(doc_scores.values(), key=lambda x: x["score"], reverse=True)[:k]

        # Add retrieval metadata to documents
        final_docs = []
        for result in sorted_results:
            doc = result["doc"]
            doc.metadata["rrf_score"] = round(result["score"], 4)
            doc.metadata["retrieval_sources"] = result["sources"]
            final_docs.append(doc)

        return final_docs


# ── Run standalone for testing ──
if __name__ == "__main__":
    from src.ingest import ingest_pipeline
    from src.embeddings import store_in_faiss, load_vectorstore

    # Load or create vectorstore
    chunks = ingest_pipeline()

    try:
        vectorstore = load_vectorstore()
    except Exception:
        vectorstore = store_in_faiss(chunks)

    # Create hybrid retriever
    retriever = HybridRetriever(vectorstore, chunks)

    # Test queries
    test_queries = [
        "What is the TRID 3-day waiting period?",
        "Section 8 kickback penalties",
        "Can AI be used in credit decisions?",
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        results = retriever.retrieve(query, k=3)
        for i, doc in enumerate(results):
            source = doc.metadata.get("source", "unknown").split("/")[-1].split("\\")[-1]
            rrf = doc.metadata.get("rrf_score", 0)
            sources = doc.metadata.get("retrieval_sources", [])
            print(f"\n  [{i+1}] Source: {source} | RRF: {rrf} | Found by: {sources}")
            print(f"      {doc.page_content[:150]}...")
