from sentence_transformers import CrossEncoder

from config import (
    RERANKER_MODEL,
    FINAL_RETRIEVAL_K
)


class Reranker:

    def __init__(self):

        print("=" * 60)
        print("Loading Cross Encoder...\n")

        self.model = CrossEncoder(RERANKER_MODEL)

        print("Cross Encoder Loaded Successfully!")
        print("=" * 60)

    def rerank(self, query, chunks, top_k=FINAL_RETRIEVAL_K):

        if len(chunks) == 0:
            return []

        sentence_pairs = [
            (query, chunk["text"])
            for chunk in chunks
        ]

        scores = self.model.predict(sentence_pairs)

        ranked = list(zip(chunks, scores))

        ranked.sort(
            key=lambda x: x[1],
            reverse=True
        )

        results = []

        print("\n========== RERANKED RESULTS ==========\n")

        for chunk, score in ranked[:top_k]:

            new_chunk = chunk.copy()

            new_chunk["rerank_score"] = float(score)

            if "retrieval_score" not in new_chunk:
                new_chunk["retrieval_score"] = 0.0

            results.append(new_chunk)

            print(f"Page : {new_chunk['page']}")
            print(f"Retrieval Score : {new_chunk['retrieval_score']:.4f}")
            print(f"Rerank Score    : {new_chunk['rerank_score']:.4f}")
            print("-" * 50)
            print(new_chunk["text"][:250])
            print()

        return results


if __name__ == "__main__":

    sample_chunks = [

        {
            "page": 1,
            "text": "Bearing installation procedure.",
            "retrieval_score": 0.52
        },

        {
            "page": 178,
            "text": "Grease lubrication. Fill the bearing completely with grease.",
            "retrieval_score": 0.91
        }

    ]

    reranker = Reranker()

    best = reranker.rerank(
        "How do I lubricate a bearing?",
        sample_chunks
    )

    print(best)