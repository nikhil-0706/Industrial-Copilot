import json

import faiss
import numpy as np

from rag.embedder import Embedder

from config import (
    FAISS_INDEX_PATH,
    METADATA_PATH,
    TOP_K
)


class Retriever:

    def __init__(self):

        print("=" * 60)
        print("Loading Retriever...")

        self.embedder = Embedder()

        self.index = faiss.read_index(
            FAISS_INDEX_PATH
        )

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        print("Retriever Ready.")
        print("=" * 60)

    def search(self, query, top_k=TOP_K):

        print()

        print(f"Query : {query}")

        query_vector = self.embedder.embed_text(query)

        query_vector = np.expand_dims(
            query_vector,
            axis=0
        )

        faiss.normalize_L2(query_vector)

        scores, indices = self.index.search(
            query_vector,
            top_k
        )

        results = []

        print()

        print("=" * 60)

        print("Retrieved Chunks")

        print("=" * 60)

        for score, idx in zip(
            scores[0],
            indices[0]
        ):

            chunk = self.metadata[idx]

            print()

            print(
                f"Similarity : {score:.4f}"
            )

            print(
                f"Page : {chunk['page']}"
            )

            print("-" * 40)

            print(
                chunk["text"][:400]
            )
            


            chunk["retrieval_score"] = float(score)
            results.append(chunk)

        return results

    def build_context(self, chunks):

        context = ""

        for chunk in chunks:

            context += chunk["text"]

            context += "\n\n"

        return context


if __name__ == "__main__":

    retriever = Retriever()

    query = input(
        "\nAsk a Question : "
    )

    retrieved = retriever.search(query)

    context = retriever.build_context(
        retrieved
    )

    print()

    print("=" * 60)

    print("Context Sent To LLM")

    print("=" * 60)

    print(context)