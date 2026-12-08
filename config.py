
"""Central configuration for the RAG Legal Assistant."""

from pathlib import Path
import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

def get_setting(name, default=""):
    value = os.getenv(name)
    if value:
        return value

    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"
LOG_DIR = BASE_DIR / "logs"

FAISS_PATH = INDEX_DIR / "legal_index.faiss"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
LOG_PATH = LOG_DIR / "queries.jsonl"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

GEMINI_MODEL = get_setting(
    "GEMINI_MODEL", "gemini-3.5-flash-lite"
)

GEMINI_API_KEY = get_setting("GEMINI_API_KEY", "")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
DEFAULT_SIMILARITY_THRESHOLD = 0.25
TEMPERATURE = 0.1

NOT_FOUND = "Not found in the provided documents."

for folder in (DATA_DIR, INDEX_DIR, LOG_DIR):
    folder.mkdir(parents=True, exist_ok=True)
