"""
Phase 2 - Rank Fusion (Reciprocal Rank Fusion — RRF)
Combines BM25 and vector retrieval results into a single ranked list.

WHY RANK FUSION?
────────────────
BM25 alone:   good at exact keywords ("SAF", "Scope 3", "41.4%")
              bad at semantics ("EV" won't match "electric vehicle")

Vector alone: good at semantics ("EV" matches "electric vehicle")
              bad at rare/exact terms (may miss specific numbers)

RRF combined: gets the best of both — consistently outperforms either alone

HOW RRF WORKS:
──────────────
For each chunk, RRF computes:
    score = 1/(k + rank_in_bm25) + 1/(k + rank_in_vector)

Where k=60 is a smoothing constant (standard value from the original paper).
Chunks that appear near the top in BOTH lists get the highest combined score.
Chunks that only appear in one list get partial credit.

Example:
    Chunk A: BM25 rank=1, vector rank=3  → 1/61 + 1/63 = 0.0321
    Chunk B: BM25 rank=5, vector rank=1  → 1/65 + 1/61 = 0.0318
    Chunk C: BM25 rank=2, vector rank=2  → 1/62 + 1/62 = 0.0323  ← wins
"""

import sys
sys.path.insert(0, '/content/drive/MyDrive/dhl-dspy-assistant/src')

from dataclasses import dataclass
from retrievers.bm25_retriever   import BM25Retriever,   RetrievalResult
from retrievers.vector_retriever import VectorRetriever


# ── RRF Result (extends RetrievalResult with fusion metadata) ─────────────────

@dataclass
class FusedResult:
    chunk_id      : str
    page_nums     : list[int]
    section       : str
    text          : str
    rrf_score     : float
    bm25_rank     : int | None    # None if chunk not in BM25 results
    vector_rank   : int | None    # None if chunk not in vector results
    bm25_score    : float | None
    vector_score  : float | None


# ── Rank Fusion ───────────────────────────────────────────────────────────────

class RankFusionRetriever:
    """
    Fuses BM25 + vector retrieval using Reciprocal Rank Fusion (RRF).

    Usage:
        retriever = RankFusionRetriever(bm25_retriever, vector_retriever)
        results   = retriever.retrieve("electric vehicle 2030", top_k=5)
    """

    def __init__(self,
                 bm25_retriever   : BM25Retriever,
                 vector_retriever : VectorRetriever,
                 k                : int = 60):
        """
        Args:
            bm25_retriever   : initialized BM25Retriever
            vector_retriever : initialized VectorRetriever
            k                : RRF smoothing constant (default 60 from paper)
        """
        self.bm25   = bm25_retriever
        self.vector = vector_retriever
        self.k      = k

    def retrieve(self,
                 query         : str,
                 top_k         : int = 5,
                 candidate_k   : int = 20) -> list[FusedResult]:
        """
        Retrieve and fuse results from both retrievers.

        Args:
            query       : natural language question
            top_k       : final number of results to return
            candidate_k : how many candidates to fetch from each retriever
                          before fusion (more = better fusion, slower)

        Returns:
            List of FusedResult sorted by RRF score descending
        """

        # Step 1: Get candidates from each retriever
        bm25_results   = self.bm25.retrieve(query,   top_k=candidate_k)
        vector_results = self.vector.retrieve(query, top_k=candidate_k)

        # Step 2: Build lookup dicts {chunk_id → (rank, result)}
        bm25_lookup   = {r.chunk_id: (i+1, r) for i, r in enumerate(bm25_results)}
        vector_lookup = {r.chunk_id: (i+1, r) for i, r in enumerate(vector_results)}

        # Step 3: Collect all unique chunk_ids from both lists
        all_chunk_ids = set(bm25_lookup.keys()) | set(vector_lookup.keys())

        # Step 4: Compute RRF score for each chunk
        fused = []
        for chunk_id in all_chunk_ids:
            bm25_rank   = bm25_lookup[chunk_id][0]   if chunk_id in bm25_lookup   else None
            vector_rank = vector_lookup[chunk_id][0] if chunk_id in vector_lookup else None
            bm25_score  = bm25_lookup[chunk_id][1].score   if chunk_id in bm25_lookup   else None
            vector_score= vector_lookup[chunk_id][1].score if chunk_id in vector_lookup else None

            # RRF formula — missing from a list = treated as rank infinity → 0 contribution
            rrf_score = 0.0
            if bm25_rank is not None:
                rrf_score += 1 / (self.k + bm25_rank)
            if vector_rank is not None:
                rrf_score += 1 / (self.k + vector_rank)

            # Get chunk text from whichever retriever has it
            result = (bm25_lookup.get(chunk_id) or vector_lookup.get(chunk_id))[1]

            fused.append(FusedResult(
                chunk_id     = chunk_id,
                page_nums    = result.page_nums,
                section      = result.section,
                text         = result.text,
                rrf_score    = round(rrf_score, 6),
                bm25_rank    = bm25_rank,
                vector_rank  = vector_rank,
                bm25_score   = bm25_score,
                vector_score = vector_score,
            ))

        # Step 5: Sort by RRF score and return top_k
        fused.sort(key=lambda x: x.rrf_score, reverse=True)
        return fused[:top_k]

    def retrieve_as_context(self, query: str, top_k: int = 5) -> str:
        """
        Returns fused results as a single context string for DSPy modules.
        Includes retrieval metadata so the model knows source quality.
        """
        results = self.retrieve(query, top_k)
        parts   = []
        for r in results:
            bm25_info   = f"BM25 rank={r.bm25_rank}"   if r.bm25_rank   else "BM25: not found"
            vector_info = f"Vector rank={r.vector_rank}" if r.vector_rank else "Vector: not found"
            parts.append(
                f"[Pages {r.page_nums} | {r.section} | RRF={r.rrf_score} | {bm25_info} | {vector_info}]\n"
                f"{r.text}"
            )
        return "\n\n---\n\n".join(parts)

    def compare_retrievers(self, query: str, top_k: int = 5):
        """
        Educational method: shows side-by-side comparison of what each
        retriever found vs what RRF selected. Great for understanding
        why fusion helps.
        """
        bm25_results   = self.bm25.retrieve(query,   top_k=top_k)
        vector_results = self.vector.retrieve(query, top_k=top_k)
        fused_results  = self.retrieve(query,         top_k=top_k)

        print(f"\n{'='*70}")
        print(f"Query: {query}")
        print(f"{'='*70}")

        print(f"\n BM25 Top {top_k}:")
        for i, r in enumerate(bm25_results, 1):
            print(f"  #{i} [{r.chunk_id}] score={r.score:<8} {r.section[:50]}")

        print(f"\n Vector Top {top_k}:")
        for i, r in enumerate(vector_results, 1):
            print(f"  #{i} [{r.chunk_id}] score={r.score:<8} {r.section[:50]}")

        print(f"\n RRF Fused Top {top_k}:")
        for i, r in enumerate(fused_results, 1):
            bm25_tag   = f"BM25#{r.bm25_rank}"     if r.bm25_rank   else "BM25:—"
            vector_tag = f"Vec#{r.vector_rank}"     if r.vector_rank else "Vec:—"
            overlap    = " BOTH" if r.bm25_rank and r.vector_rank else "⚡ ONE"
            print(f"  #{i} [{r.chunk_id}] rrf={r.rrf_score} {bm25_tag:8} {vector_tag:6} {overlap}")
            print(f"       {r.section[:60]}")


# ── Main (test run) ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")

    print("🔄 Initializing retrievers...")
    bm25   = BM25Retriever.from_chunks_file("/content/drive/MyDrive/dhl-dspy-assistant/data/chunks.json")
    vector = VectorRetriever.from_chunks_file("/content/drive/MyDrive/dhl-dspy-assistant/data/chunks.json")
    fuser  = RankFusionRetriever(bm25, vector)

    test_queries = [
        "electric vehicle fleet 2030 target",
        "sustainable aviation fuel SAF emissions",
        "renewable energy buildings carbon neutral",
    ]

    for query in test_queries:
        fuser.compare_retrievers(query, top_k=5)
