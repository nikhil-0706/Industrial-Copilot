from rag.retriever import Retriever
from rag.bm25_retriever import BM25Retriever

from config import (
    RRF_K,
    HYBRID_TOP_K
)


class HybridRetriever:

    def __init__(self):

        print("=" * 60)
        print("Loading Hybrid Retriever...")
        print("=" * 60)

        self.faiss = Retriever()
        self.bm25 = BM25Retriever()

    def reciprocal_rank_fusion(self, dense, sparse):

        fused = {}

        # Dense Retrieval
        for rank, chunk in enumerate(dense):

            cid = chunk["chunk_id"]

            if cid not in fused:

                fused[cid] = chunk.copy()
                fused[cid]["rrf_score"] = 0

            fused[cid]["rrf_score"] += 1 / (RRF_K + rank + 1)

        # BM25 Retrieval
        for rank, chunk in enumerate(sparse):

            cid = chunk["chunk_id"]

            if cid not in fused:

                fused[cid] = chunk.copy()
                fused[cid]["rrf_score"] = 0

            fused[cid]["rrf_score"] += 1 / (RRF_K + rank + 1)

        results = sorted(

            fused.values(),

            key=lambda x: x["rrf_score"],

            reverse=True

        )

        return results[:HYBRID_TOP_K]

    def remove_duplicates(self, chunks):
        """
        Remove duplicate chunks based on chunk_id.
        """

        seen = set()
        unique = []

        for chunk in chunks:

            cid = chunk["chunk_id"]

            if cid in seen:
                continue

            seen.add(cid)
            unique.append(chunk)

        return unique

    def search(self, query):

        dense = self.faiss.search(query)

        sparse = self.bm25.search(query)

        results = self.reciprocal_rank_fusion(
            dense,
            sparse
        )

        results = self.remove_duplicates(results)

        return results

    def build_context(self, chunks):

        context = ""

        for i, chunk in enumerate(chunks, start=1):

            context += (
                f"\n========== Document {i} ==========\n"
                f"Source : {chunk['source']}\n"
                f"Page   : {chunk['page']}\n\n"
                f"{chunk['text']}\n"
            )

        return context


if __name__ == "__main__":

    retriever = HybridRetriever()

    docs = retriever.search(
        "How do I lubricate a bearing?"
    )

    print("\nRetrieved Documents")

    print("=" * 60)

    for doc in docs:

        print(f"\nPage : {doc['page']}")
        print(f"RRF Score : {doc['rrf_score']:.5f}")
        print("-" * 40)
        print(doc["text"][:250])