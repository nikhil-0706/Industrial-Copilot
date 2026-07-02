import json
import os

from rag.pdf_loader import load_pdf

from config import (
    PDF_PATH,
    CHUNKS_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


class Chunker:

    def __init__(self):

        self.pages = []

        self.chunks = []

    def create_chunks(
        self,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    ):

        chunk_id = 0

        for page in self.pages:

            words = page["text"].split()

            start = 0

            while start < len(words):

                end = start + chunk_size

                chunk_words = words[start:end]

                chunk = " ".join(chunk_words)

                self.chunks.append({

                    "chunk_id": chunk_id,

                    "page": page["page"],

                    "source": page["source"],

                    "text": chunk

                })

                chunk_id += 1

                start += chunk_size - overlap

    def save_chunks(self):

        os.makedirs(
            os.path.dirname(CHUNKS_PATH),
            exist_ok=True
        )

        with open(
            CHUNKS_PATH,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.chunks,
                file,
                indent=4,
                ensure_ascii=False
            )

    def run(self):

        print("=" * 60)

        self.pages = load_pdf(PDF_PATH)

        print()

        print("Creating Chunks...")

        self.create_chunks()

        print(
            f"Chunks Created : {len(self.chunks)}"
        )

        self.save_chunks()

        print()

        print("Chunks Saved Successfully")

        print()

        print(CHUNKS_PATH)

        print("=" * 60)


if __name__ == "__main__":

    chunker = Chunker()

    chunker.run()