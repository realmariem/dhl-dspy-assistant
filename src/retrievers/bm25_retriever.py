"""
Phase 2 - BM25 Retriever
Keyword-based retrieval using the BM25 algorithm.

BM25 = Best Match 25
- Works on word frequency + document length
- pros : Great for exact keyword matches 
- cons : misses semantic similarity ("EV" won't match "electric vehicle")

That weakness is exactly why i combine it with vector retrieval in rank_fusion.py in later steps
"""

import json
import re
import string
from pathlib import Path
from dataclasses import dataclass

from rank_bm25 import BM25Okapi


# ── Data class for results ────────────────────────────────────────────────────

@dataclass
class RetrievalResult:
    chunk_id   : str
    page_nums  : list[int]
    section    : str
    text       : str
    score      : float
    retriever  : str        # "bm25" or "vector" — useful for logging


# ── Tokenizer ─────────────────────────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    """
    Simple but effective tokenizer for BM25:
    - Lowercase
    - Remove punctuation
    - Split on whitespace
    - Remove very short tokens (noise)

    i do not use NLTK/spaCy to keep dependencies
     minimal for Colab.
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [t for t in tokens if len(t) > 2]   # remove "a", "of", "in" etc.
    return tokens


# ── BM25 Retriever ────────────────────────────────────────────────────────────

class BM25Retriever:
    """
    BM25-based retriever over DHL sustainability report chunks.

    Usage:
        retriever = BM25Retriever.from_chunks_file("data/chunks.json")
        results   = retriever.retrieve("electric vehicle fleet 2030", top_k=5)
    """

    def __init__(self, chunks: list[dict]):
        self.chunks    = chunks
        self.corpus    = [tokenize(c["text"]) for c in chunks]
        self.bm25      = BM25Okapi(self.corpus)
        print(f" BM25 index built over {len(chunks)} chunks")

    @classmethod
    def from_chunks_file(cls, path: str | Path = "/content/drive/MyDrive/dhl-dspy-assistant/data/chunks.json") -> "BM25Retriever":
        with open(path, encoding="utf-8") as f:
            chunks = json.load(f)
        return cls(chunks)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """
        Retrieve top_k chunks most relevant to the query.

        Args:
            query  : natural language question or keyword string
            top_k  : number of results to return

        Returns:
            List of RetrievalResult sorted by BM25 score descending
        """
        query_tokens = tokenize(query)
        scores       = self.bm25.get_scores(query_tokens)

        # Pair each chunk with its score and sort
        ranked = sorted(
            zip(self.chunks, scores),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        results = []
        for chunk, score in ranked:
            results.append(RetrievalResult(
                chunk_id  = chunk["chunk_id"],
                page_nums = chunk["page_nums"],
                section   = chunk["section"],
                text      = chunk["text"],
                score     = round(float(score), 4),
                retriever = "bm25",
            ))

        return results

    def retrieve_as_context(self, query: str, top_k: int = 5) -> str:
        """
        Convenience method: returns retrieved chunks as a single
        context string ready to pass into a DSPy module.
        """
        results = self.retrieve(query, top_k)
        parts   = []
        for r in results:
            parts.append(
                f"[Pages {r.page_nums} | Section: {r.section} | BM25 Score: {r.score}]\n"
                f"{r.text}"
            )
        return "\n\n---\n\n".join(parts)


# ── Main (test run) ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    retriever = BM25Retriever.from_chunks_file("/content/drive/MyDrive/dhl-dspy-assistant/data/chunks.json")

    test_queries = [
        "electric vehicle fleet 2030 target",
        "sustainable aviation fuel SAF emissions",
        "GoGreen renewable energy buildings",
        "scope 3 greenhouse gas carbon neutral",
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        results = retriever.retrieve(query, top_k=3)
        for i, r in enumerate(results, 1):
            print(f"\n  #{i} [{r.chunk_id}] pages={r.page_nums} score={r.score}")
            print(f"      Section : {r.section}")
            print(f"      Preview : {r.text[:120]}...")
