"""
EXERCISE 1: Build a Hybrid Retriever from scratch
==================================================

GOAL: You will write the code that combines vector search + BM25 keyword search.
This is the CORE skill interviewers will ask about.

INSTRUCTIONS:
- Read the comments, understand what each function should do
- Fill in the code where you see "YOUR CODE HERE"
- Run this file to test: python exercises/exercise_01_retriever.py
- If stuck, look at src/retriever.py for hints (but TRY first!)

CONCEPTS TO REMEMBER:
- Vector search = finds chunks by MEANING (synonyms work)
- BM25 search = finds chunks by KEYWORDS (exact match)
- Hybrid = run BOTH, then merge the results
- RRF (Reciprocal Rank Fusion) = a way to merge two ranked lists
  Formula: score = 1/(k + rank) where k=60 is standard
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS


class MyHybridRetriever:
    """Your hybrid retriever that combines vector + keyword search."""

    def __init__(self, vectorstore: FAISS, documents: list[Document]):
        self.vectorstore = vectorstore
        self.documents = documents

        # TASK 1: Build the BM25 index
        # BM25 needs a list of tokenized documents (list of lists of words)
        # Example: [["hello", "world"], ["foo", "bar"]]
        #
        # Hint: For each document, take its .page_content, lowercase it,
        # and split on spaces to get a list of words.
        #
        # YOUR CODE HERE (2 lines):
        tokenized_docs = [doc.page_content.lower().split() for doc in documents]  # Create a list of tokenized documents
        self.bm25 = BM25Okapi(tokenized_docs)
        # pass  # Remove this line when you add your code

    def vector_search(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        """
        TASK 2: Search using vector embeddings (semantic search).

        Use self.vectorstore to find the k most similar chunks.
        Hint: FAISS has a method called similarity_search_with_score(query, k=k)

        YOUR CODE HERE (1 line — return the results):
        """
        return self.vectorstore.similarity_search_with_score(query, k=k)
        pass  # Replace with your code

    def bm25_search(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        """
        TASK 3: Search using BM25 keyword matching.

        Steps:
        1. Tokenize the query (lowercase + split on spaces)
        2. Use self.bm25.get_scores(tokenized_query) to get scores for ALL documents
        3. Sort indices by score (highest first), take top k
        4. Return list of (document, score) tuples for docs with score > 0

        YOUR CODE HERE (~5 lines):
        """
        tokenized_query = query.lower().split()  # Tokenize the query
        scores = self.bm25.get_scores(tokenized_query)  # Get BM25 scores
        scored_docs = [(self.documents[i], scores[i]) for i in range(len(scores)) if scores[i] > 0]  # Pair docs with scores
        scored_docs.sort(key=lambda x: x[1], reverse=True)  # Sort by score
        return scored_docs[:k]  # Return top k results  
        #pass  # Replace with your code

    def hybrid_search(self, query: str, k: int = 5) -> list[Document]:
        """
        TASK 4: Combine vector + BM25 results using Reciprocal Rank Fusion.

        Steps:
        1. Get results from both vector_search and bm25_search (use k*2 for each)
        2. For each result, calculate RRF score: 1 / (60 + rank + 1)
           where rank is the position in the results list (0, 1, 2, ...)
        3. If a document appears in BOTH result sets, ADD the RRF scores together
        4. Sort by total RRF score (highest first)
        5. Return top k documents

        This is the hardest task. Think about it step by step.
        Use a dictionary to track scores: {chunk_id: {"doc": doc, "score": total_score}}

        YOUR CODE HERE (~15-20 lines):
        """
        vector_results = self.vector_search(query, k=k*2)   # Get vector search results
        bm25_results = self.bm25_search(query, k=k*2)       # Get BM25 search results
        rrf_scores = {}
        # Process vector results
        for rank, (doc, _) in enumerate(vector_results):
            rrf_score = 1 / (60 + rank + 1)  # Calculate RRF score
            rrf_scores[doc.metadata["chunk_id"]] = {"doc": doc, "score": rrf_score}  # Store in dict
        # Process BM25 results
        for rank, (doc, _) in enumerate(bm25_results):
            rrf_score = 1 / (60 + rank + 1)  # Calculate RRF score
            if doc.metadata["chunk_id"] in rrf_scores:
                rrf_scores[doc.metadata["chunk_id"]]["score"] += rrf_score  # Add score if doc already exists
            else:
                rrf_scores[doc.metadata["chunk_id"]] = {"doc": doc, "score": rrf_score}  # Store new doc
        # Sort by total RRF score
        sorted_docs = sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)
        return [entry["doc"] for entry in sorted_docs[:k]]  # Return top k documents        
        #pass  # Replace with your code


# ═══════════════════════════════════════════
# TEST YOUR CODE — Run: python exercises/exercise_01_retriever.py
# ═══════════════════════════════════════════
if __name__ == "__main__":
    from src.ingest import ingest_pipeline
    from src.embeddings import load_vectorstore

    print("Loading documents and FAISS index...")
    chunks = ingest_pipeline()
    vectorstore = load_vectorstore()

    print("\nCreating YOUR hybrid retriever...")
    retriever = MyHybridRetriever(vectorstore, chunks)

    # Test 1: Vector search should work
    print("\n--- TEST 1: Vector Search ---")
    v_results = retriever.vector_search("What is TRID?", k=3)
    if v_results and len(v_results) > 0:
        print(f"  PASS: Got {len(v_results)} results")
    else:
        print("  FAIL: No results from vector search")

    # Test 2: BM25 search should work
    print("\n--- TEST 2: BM25 Search ---")
    b_results = retriever.bm25_search("Section 8 kickback penalties", k=3)
    if b_results and len(b_results) > 0:
        print(f"  PASS: Got {len(b_results)} results")
    else:
        print("  FAIL: No results from BM25 search")

    # Test 3: Hybrid search should combine both
    print("\n--- TEST 3: Hybrid Search ---")
    h_results = retriever.hybrid_search("What are TRID penalties?", k=3)
    if h_results and len(h_results) > 0:
        print(f"  PASS: Got {len(h_results)} results")
        for i, doc in enumerate(h_results):
            import os
            src = os.path.basename(doc.metadata.get("source", "unknown"))
            print(f"    [{i+1}] {src}: {doc.page_content[:60]}...")
    else:
        print("  FAIL: No results from hybrid search")

    # Test 4: Hybrid should find things neither search alone would rank #1
    print("\n--- TEST 4: Hybrid beats individual searches ---")
    query = "Can AI discriminate in lending decisions?"
    h_results = retriever.hybrid_search(query, k=3)
    if h_results:
        sources = [os.path.basename(d.metadata.get("source", "")) for d in h_results]
        if "ecoa_summary.txt" in sources:
            print(f"  PASS: Found ECOA doc for AI discrimination query")
        else:
            print(f"  CHECK: Got {sources} — expected ecoa_summary.txt in results")
    else:
        print("  FAIL: No results")

    print("\n" + "=" * 50)
    print("Done! If all tests pass, you understand hybrid retrieval.")
    print("Now go explain it to someone (or to your LinkedIn post).")
