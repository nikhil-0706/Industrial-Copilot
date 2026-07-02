import json
import re

from rank_bm25 import BM25Okapi

from config import (
    METADATA_PATH,
    INITIAL_RETRIEVAL_K
)


class BM25Retriever:

    def __init__(self):

        print("=" * 60)
        print("Loading BM25 Retriever...")

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            self.metadata = json.load(f)

        self.tokenized_corpus = [

            self.tokenize(chunk["text"])

            for chunk in self.metadata

        ]

        self.bm25 = BM25Okapi(
            self.tokenized_corpus
        )

        print("BM25 Ready.")
        print("=" * 60)

    def tokenize(self, text):

        text = text.lower()

        return re.findall(r"\w+", text)

    def search(
        self,
        query,
        top_k=INITIAL_RETRIEVAL_K
    ):

        tokenized_query = self.tokenize(query)

        scores = self.bm25.get_scores(
            tokenized_query
        )

        ranked = sorted(

            zip(self.metadata, scores),

            key=lambda x: x[1],

            reverse=True

        )

        results = []

        for chunk, score in ranked[:top_k]:

            chunk = chunk.copy()

            chunk["bm25_score"] = float(score)

            results.append(chunk)

        return results


if __name__ == "__main__":

    bm = BM25Retriever()

    docs = bm.search(
        "How do I lubricate a bearing?"
    )

    for doc in docs:

        print()

        print(doc["page"])

        print(doc["bm25_score"])

        print(doc["text"][:200])