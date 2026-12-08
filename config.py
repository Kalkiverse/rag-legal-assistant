"""Central configuration for the RAG Legal Assistant."""
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"
LOG_DIR = BASE_DIR / "logs"
FAISS_PATH = INDEX_DIR / "legal_index.faiss"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
LOG_PATH = LOG_DIR / "queries.jsonl"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
DEFAULT_SIMILARITY_THRESHOLD = 0.25
TEMPERATURE = 0.1
NOT_FOUND = "Not found in the provided documents."

for folder in (DATA_DIR, INDEX_DIR, LOG_DIR):
    folder.mkdir(parents=True, exist_ok=True)
