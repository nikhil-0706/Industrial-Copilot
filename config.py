import os

# ==========================================================
# PROJECT PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")

MANUALS_DIR = os.path.join(DATA_DIR, "manuals")

PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

# ==========================================================
# FILES
# ==========================================================

PDF_PATH = os.path.join(
    MANUALS_DIR,
    "maintenance_manual.pdf"
)

CHUNKS_PATH = os.path.join(
    PROCESSED_DIR,
    "chunks.json"
)

METADATA_PATH = os.path.join(
    PROCESSED_DIR,
    "metadata.json"
)

FAISS_INDEX_PATH = os.path.join(
    PROCESSED_DIR,
    "faiss_index.bin"
)

# ==========================================================
# MODELS
# ==========================================================

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

LLM_MODEL = "qwen2.5:3b"

# ==========================================================
# CHUNKING
# ==========================================================

CHUNK_SIZE = 200

CHUNK_OVERLAP = 40

TOP_K = 5

# ==========================================================
# RERANKER
# ==========================================================

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

INITIAL_RETRIEVAL_K = 10

FINAL_RETRIEVAL_K = 3

# ==========================================================
# HYBRID SEARCH
# ==========================================================

RRF_K = 60

HYBRID_TOP_K = 10
