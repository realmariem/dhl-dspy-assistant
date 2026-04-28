"""
Phase 3 - Document Retrieval Tool
Wraps RankFusionRetriever as a callable tool for the DSPy ReAct agent.

In DSPy, a tool is just a Python function with:
- A clear name
- A descriptive docstring (the agent reads this to decide when to use it)
- Typed inputs and outputs
"""

import sys
sys.path.insert(0, '/content/drive/MyDrive/dhl-dspy-assistant/src')

from retrievers.bm25_retriever   import BM25Retriever
from retrievers.vector_retriever import VectorRetriever
from retrievers.rank_fusion      import RankFusionRetriever


# ── Initialize retrievers once at module load (avoid re-indexing) ─────────────

_bm25_retriever   = None
_vector_retriever = None
_fusion_retriever = None


def _get_retriever() -> RankFusionRetriever:
    
    global _bm25_retriever, _vector_retriever, _fusion_retriever

    if _fusion_retriever is None:
        print(" Initializing retrieval pipeline...")
        _bm25_retriever   = BM25Retriever.from_chunks_file("/content/drive/MyDrive/dhl-dspy-assistant/data/chunks.json")
        _vector_retriever = VectorRetriever.from_chunks_file("/content/drive/MyDrive/dhl-dspy-assistant/data/chunks.json")
        _fusion_retriever = RankFusionRetriever(_bm25_retriever, _vector_retriever)
        print(" Retrieval pipeline ready")

    return _fusion_retriever


# ── Tool Definition ───────────────────────────────────────────────────────────

def retrieve_dhl_docs(query: str, top_k: int = 4) -> str:
    """
    Search the DHL 2024 Sustainability Report for relevant information.
    Use this tool when you need facts, figures, targets, or policies
    from the DHL sustainability report.

    Args:
        query : keyword or natural language search query
        top_k : number of document chunks to retrieve (default 4)

    Returns:
        Relevant passages from the DHL report with page references
    """
    retriever = _get_retriever()
    results   = retriever.retrieve(query, top_k=top_k)

    if not results:
        return "No relevant information found in the DHL report for this query."

    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"[Source {i} | Pages {r.page_nums} | Section: {r.section}]\n"
            f"{r.text}"
        )

    return "\n\n---\n\n".join(parts)


def retrieve_dhl_docs_with_scores(query: str, top_k: int = 4) -> dict:
    """
    Same as retrieve_dhl_docs but also returns retrieval metadata.
    Used internally for MLflow logging.
    """
    retriever = _get_retriever()
    results   = retriever.retrieve(query, top_k=top_k)

    context = []
    metadata = []
    for i, r in enumerate(results, 1):
        context.append(
            f"[Source {i} | Pages {r.page_nums} | Section: {r.section}]\n"
            f"{r.text}"
        )
        metadata.append({
            "chunk_id"    : r.chunk_id,
            "page_nums"   : r.page_nums,
            "section"     : r.section,
            "rrf_score"   : r.rrf_score,
            "bm25_rank"   : r.bm25_rank,
            "vector_rank" : r.vector_rank,
        })

    return {
        "context"  : "\n\n---\n\n".join(context),
        "metadata" : metadata,
        "top_score": results[0].rrf_score if results else 0.0,
    }


# ── Main (test run) ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_queries = [
        "electric vehicle target 2030",
        "sustainable aviation fuel",
        "renewable energy buildings",
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Tool call: retrieve_dhl_docs('{query}')")
        print(f"{'='*60}")
        result = retrieve_dhl_docs(query, top_k=2)
        print(result[:400], "...")
