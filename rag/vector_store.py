import json
import os

import faiss

from rag.embedder import Embedder

from config import (
    CHUNKS_PATH,
    METADATA_PATH,
    FAISS_INDEX_PATH
)


class VectorStore:

    def __init__(self):

        self.embedder = Embedder()

        self.metadata = []

        self.index = None

    def load_chunks(self):

        print()

        print("Loading Chunks...")

        with open(
            CHUNKS_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        print(
            f"Loaded {len(self.metadata)} chunks."
        )

    def create_embeddings(self):

        texts = [
            chunk["text"]
            for chunk in self.metadata
        ]

        print()

        print("Generating Embeddings...")

        vectors = self.embedder.embed_texts(texts)

        print()

        print("Embeddings Generated Successfully!")

        return vectors

    def build_index(self):

        vectors = self.create_embeddings()

        print()

        print("Normalizing Embeddings...")

        faiss.normalize_L2(vectors)

        dimension = vectors.shape[1]

        self.index = faiss.IndexFlatIP(
            dimension
        )

        self.index.add(vectors)

        print()

        print("FAISS Index Created Successfully!")

        print()

        print(
            f"Embedding Dimension : {dimension}"
        )

        print(
            f"Vectors Stored : {self.index.ntotal}"
        )

    def save(self):

        os.makedirs(
            os.path.dirname(
                FAISS_INDEX_PATH
            ),
            exist_ok=True
        )

        faiss.write_index(
            self.index,
            FAISS_INDEX_PATH
        )

        with open(
            METADATA_PATH,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.metadata,
                file,
                indent=4,
                ensure_ascii=False
            )

        print()

        print("Vector Database Saved Successfully!")

    def run(self):

        print("=" * 60)

        self.load_chunks()

        self.build_index()

        self.save()

        print("=" * 60)


if __name__ == "__main__":

    vector_store = VectorStore()

    vector_store.run()