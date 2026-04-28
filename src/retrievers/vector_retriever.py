"""
Phase 2 - Vector Retriever

Semantic retrieval using ChromaDB +
sentence-transformers embeddings.

Vector retrieval = meaning-based search
pros : catches semantic similarity ("EV" matches "electric vehicle")
cons: can miss exact rare keywords ("SAF", specific numbers)

That weakness is why i combine it with BM25 in rank_fusion.py in later steps
"""

import json
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

import sys
sys.path.insert(0, '/content/drive/MyDrive/dhl-dspy-assistant/src')

from retrievers.bm25_retriever import RetrievalResult  

# ── Vector Retriever ──────────────────────────────────────────────────────────

class VectorRetriever:
    """
    Semantic retriever using ChromaDB + all-MiniLM-L6-v2 embeddings.

    The embedding model (all-MiniLM-L6-v2):
     has 384-dimensional vectors

    Usage:
        retriever = VectorRetriever.from_chunks_file("chunks.json")
        results   = retriever.retrieve("electric vehicle sustainability", top_k=5)
    """

    COLLECTION_NAME  = "dhl_sustainability"
    EMBEDDING_MODEL  = "all-MiniLM-L6-v2"
    
    def __init__(self, chunks: list[dict], persist_dir: str = "/content/drive/MyDrive/dhl-dspy-assistant/data/chromadb"):
        self.chunks       = chunks
        self.persist_dir  = persist_dir

        # Embedding function 
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=self.EMBEDDING_MODEL
        )

        # ChromaDB client 
        self.client = chromadb.PersistentClient(path=persist_dir)

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"}   # cosine similarity for text
        )

        # Index chunks if collection is empty
        if self.collection.count() == 0:
            self._index_chunks()
        else:
            print(f"ChromaDB loaded existing index ({self.collection.count()} chunks)")

    @classmethod
    def from_chunks_file(cls,
                         path       : str | Path = "/content/drive/MyDrive/dhl-dspy-assistant/data/chunks.json",
                         persist_dir: str        = "/content/drive/MyDrive/dhl-dspy-assistant/data/chromadb") -> "VectorRetriever":
        with open(path, encoding="utf-8") as f:
            chunks = json.load(f)
        return cls(chunks, persist_dir)

    def _index_chunks(self):
        """
        Embed all chunks and store in ChromaDB.
        Only runs once — next time, it load from disk.
        """
        print(f" Indexing {len(self.chunks)} chunks into ChromaDB...")
        print(f"   Embedding model: {self.EMBEDDING_MODEL}")
        print(f"   This may take 1-2 minutes on first run...")

        # ChromaDB expects parallel lists
        ids        = [c["chunk_id"]               for c in self.chunks]
        documents  = [c["text"]                   for c in self.chunks]
        metadatas  = [
            {
                "page_nums" : str(c["page_nums"]),   # ChromaDB needs strings
                "section"   : c["section"][:100],    # cap length
                "word_count": c["word_count"],
            }
            for c in self.chunks
        ]

        # Add in batches to avoid memory issues
        BATCH_SIZE = 20
        for i in range(0, len(ids), BATCH_SIZE):
            batch_end = min(i + BATCH_SIZE, len(ids))
            self.collection.add(
                ids       = ids[i:batch_end],
                documents = documents[i:batch_end],
                metadatas = metadatas[i:batch_end],
            )
            print(f"   Indexed chunks {i+1}–{batch_end} / {len(ids)}")

        print(f" ChromaDB index built: {self.collection.count()} chunks stored")

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """
        Retrieve top_k semantically similar chunks for the query.

        Args:
            query  : natural language question
            top_k  : number of results to return

        Returns:
            List of RetrievalResult sorted by cosine similarity descending
        """
        raw = self.collection.query(
            query_texts = [query],
            n_results   = top_k,
        )

        results = []
        for i in range(len(raw["ids"][0])):
            chunk_id = raw["ids"][0][i]
            text     = raw["documents"][0][i]
            meta     = raw["metadatas"][0][i]
            distance = raw["distances"][0][i]

            # ChromaDB returns cosine distance (0=identical)
            # Convert to similarity score (1=identical, 0=opposite)
            similarity = round(1 - distance, 4)

            results.append(RetrievalResult(
                chunk_id  = chunk_id,
                page_nums = eval(meta["page_nums"]),   # convert string back to list
                section   = meta["section"],
                text      = text,
                score     = similarity,
                retriever = "vector",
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
                f"[Pages {r.page_nums} | Section: {r.section} | Similarity: {r.score}]\n"
                f"{r.text}"
            )
        return "\n\n---\n\n".join(parts)


# ── Main (test run) ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    retriever = VectorRetriever.from_chunks_file("/content/drive/MyDrive/dhl-dspy-assistant/data/chunks.json")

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
