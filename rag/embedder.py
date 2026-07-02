from sentence_transformers import SentenceTransformer
import numpy as np

from config import EMBEDDING_MODEL


class Embedder:
    """
    Loads the embedding model once and provides
    functions to convert text into embeddings.
    """

    def __init__(self):

        print("=" * 60)
        print("Loading Embedding Model...")
        print()

        self.model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        print("Embedding Model Loaded Successfully!")
        print("=" * 60)

    def embed_text(self, text):

        embedding = self.model.encode(
            text,
            convert_to_numpy=True
        )

        embedding = embedding.astype(np.float32)

        return embedding

    def embed_texts(self, texts):

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        embeddings = embeddings.astype(np.float32)

        return embeddings


if __name__ == "__main__":

    embedder = Embedder()

    sample = [
        "How do I lubricate a bearing?",
        "Bearing inspection procedure"
    ]

    vectors = embedder.embed_texts(sample)

    print()

    print("Embedding Shape :", vectors.shape)

    print()

    print(vectors[0][:10])