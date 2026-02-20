"""Hybrid retriever combining FAISS vector search with BM25 keyword search via RRF."""

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from src.config import TOP_K


class HybridRetriever:
    """Combines dense (FAISS) and sparse (BM25) retrieval using Reciprocal Rank Fusion."""

    def __init__(self, vectorstore: FAISS, documents: list[Document]):
        self.vectorstore = vectorstore
        self.documents = documents

        tokenized_docs = [doc.page_content.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)

    def _vector_search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """Dense retrieval using FAISS embeddings."""
        return self.vectorstore.similarity_search_with_score(query, k=k)

    def _bm25_search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """Sparse retrieval using BM25 keyword matching."""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.documents[i], scores[i]) for i in top_indices if scores[i] > 0]

    def retrieve(self, query: str, k: int = TOP_K) -> list[Document]:
        """
        Hybrid retrieval using Reciprocal Rank Fusion (RRF).

        Runs both vector and BM25 search, merges results using RRF scoring,
        and returns the top-k documents. Documents appearing in both result
        sets get boosted scores.
        """
        rrf_k = 60

        vector_results = self._vector_search(query, k=k * 2)
        bm25_results = self._bm25_search(query, k=k * 2)

        doc_scores: dict[int, dict] = {}

        for rank, (doc, _score) in enumerate(vector_results):
            chunk_id = doc.metadata.get("chunk_id", id(doc))
            if chunk_id not in doc_scores:
                doc_scores[chunk_id] = {"doc": doc, "score": 0.0, "sources": []}
            doc_scores[chunk_id]["score"] += 1.0 / (rrf_k + rank + 1)
            doc_scores[chunk_id]["sources"].append("vector")

        for rank, (doc, _score) in enumerate(bm25_results):
            chunk_id = doc.metadata.get("chunk_id", id(doc))
            if chunk_id not in doc_scores:
                doc_scores[chunk_id] = {"doc": doc, "score": 0.0, "sources": []}
            doc_scores[chunk_id]["score"] += 1.0 / (rrf_k + rank + 1)
            doc_scores[chunk_id]["sources"].append("bm25")

        sorted_results = sorted(doc_scores.values(), key=lambda x: x["score"], reverse=True)[:k]

        final_docs = []
        for result in sorted_results:
            doc = result["doc"]
            doc.metadata["rrf_score"] = round(result["score"], 4)
            doc.metadata["retrieval_sources"] = result["sources"]
            final_docs.append(doc)

        return final_docs


if __name__ == "__main__":
    from src.ingest import ingest_pipeline
    from src.embeddings import store_in_faiss, load_vectorstore

    chunks = ingest_pipeline()

    try:
        vectorstore = load_vectorstore()
    except Exception:
        vectorstore = store_in_faiss(chunks)

    retriever = HybridRetriever(vectorstore, chunks)

    test_queries = [
        "What is the TRID 3-day waiting period?",
        "Section 8 kickback penalties",
        "Can AI be used in credit decisions?",
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        results = retriever.retrieve(query, k=3)
        for i, doc in enumerate(results):
            source = doc.metadata.get("source", "unknown").split("/")[-1].split("\\")[-1]
            rrf = doc.metadata.get("rrf_score", 0)
            sources = doc.metadata.get("retrieval_sources", [])
            print(f"  [{i+1}] {source} | RRF: {rrf} | via: {sources}")
            print(f"      {doc.page_content[:150]}...")
