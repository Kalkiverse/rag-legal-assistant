"""Streamlit interface for the RAG Legal Assistant."""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from sentence_transformers import SentenceTransformer

from config import (
    DATA_DIR, DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_TOP_K, LOG_DIR, LOG_PATH,
    NOT_FOUND, EMBEDDING_MODEL_NAME,
)
from generator import answer_question
from ingest import build_index, load_saved_index
from retriever import retrieve


st.set_page_config(page_title="RAG – Legal Assistant", page_icon="⚖️", layout="wide")


@st.cache_resource
def load_embedding_model():
    """Load the embedding model once per Streamlit server process."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def append_log(record: dict) -> None:
    """Append one JSON object per line to the query log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_uploaded_files(uploaded_files) -> tuple[list[Path], list[str]]:
    """Validate and save uploaded PDF/TXT files to the data directory."""
    saved, errors = [], []
    for uploaded in uploaded_files:
        suffix = Path(uploaded.name).suffix.lower()
        if suffix not in {".pdf", ".txt"}:
            errors.append(f"{uploaded.name}: unsupported format; use PDF or TXT.")
            continue
        content = uploaded.getvalue()
        if not content:
            errors.append(f"{uploaded.name}: file is empty.")
            continue
        destination = DATA_DIR / Path(uploaded.name).name
        try:
            destination.write_bytes(content)
            # Validate now so corrupt files are reported at upload time.
            from ingest import extract_document
            extract_document(destination)
            saved.append(destination)
        except Exception as exc:
            destination.unlink(missing_ok=True)
            errors.append(f"{uploaded.name}: {exc}")
    return saved, errors


def refresh_index_state():
    """Load saved index state into Streamlit session state."""
    try:
        index, chunks = load_saved_index()
        st.session_state.faiss_index = index
        st.session_state.chunks = chunks
        st.session_state.index_error = None
    except Exception as exc:
        st.session_state.faiss_index = None
        st.session_state.chunks = []
        st.session_state.index_error = str(exc)


if "faiss_index" not in st.session_state:
    refresh_index_state()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_feedback_id" not in st.session_state:
    st.session_state.pending_feedback_id = None

st.title("⚖️ RAG – Legal Assistant")
st.caption(
    "Ask questions about the legal PDF/TXT documents uploaded by the admin. "
    "Answers are grounded in retrieved passages and include document citations."
)

with st.sidebar:
    st.header("Admin panel")
    uploads = st.file_uploader(
        "Upload legal documents", type=["pdf", "txt"], accept_multiple_files=True
    )
    if st.button("Save uploaded files", use_container_width=True):
        if not uploads:
            st.warning("Choose at least one PDF or TXT file first.")
        else:
            saved, errors = save_uploaded_files(uploads)
            if saved:
                st.success(f"Saved and validated {len(saved)} file(s).")
            for error in errors:
                st.error(error)

    if st.button("Build / Rebuild index", type="primary", use_container_width=True):
        documents = sorted(
            p for p in DATA_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in {".pdf", ".txt"}
        )
        if not documents:
            st.error("No legal documents found. Upload and save PDF/TXT files first.")
        else:
            try:
                with st.spinner("Extracting text, creating embeddings, and building index..."):
                    model = load_embedding_model()
                    count, chunks = build_index(documents, model)
                    index, saved_chunks = load_saved_index()
                    st.session_state.faiss_index = index
                    st.session_state.chunks = saved_chunks
                st.success(f"Index built successfully: {count} text chunks.")
            except Exception as exc:
                st.error(f"Index build failed: {exc}")

    st.subheader("Indexed documents")
    if st.session_state.chunks:
        names = sorted({item["doc_name"] for item in st.session_state.chunks})
        for name in names:
            st.write(f"📄 {name}")
    else:
        st.info("No index loaded yet.")

    top_k = st.slider("Top-k passages", min_value=1, max_value=10,
                      value=DEFAULT_TOP_K)
    threshold = st.slider("Similarity threshold", min_value=0.0, max_value=1.0,
                          value=float(DEFAULT_SIMILARITY_THRESHOLD), step=0.05)

    if st.session_state.get("index_error"):
        st.error(st.session_state.index_error)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources") is not None:
            with st.expander("View sources"):
                if message["sources"]:
                    for i, source in enumerate(message["sources"], start=1):
                        st.markdown(
                            f'**[{i}] {source["doc_name"]} — Page {source["page_no"]}**  '
                            f'(similarity: {source["score"]:.3f})'
                        )
                        st.write(source["text"])
                else:
                    st.write("No matching passages were retrieved.")
            st.caption("This is general legal information, not legal advice.")

with st.form("question_form", clear_on_submit=True):
    question = st.text_input("Ask a legal question")
    submitted = st.form_submit_button("Submit", type="primary")

if submitted:
    if not question.strip():
        st.warning("Please enter a question before submitting.")
    elif st.session_state.faiss_index is None:
        st.error("No index is available. Upload documents and build the index first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        start_time = time.perf_counter()
        retrieved = []
        try:
            with st.spinner("Searching documents and preparing an answer..."):
                model = load_embedding_model()
                retrieved = retrieve(
                    question, model, st.session_state.faiss_index,
                    st.session_state.chunks, top_k=top_k, threshold=threshold,
                )
                answer = answer_question(question, retrieved)
            elapsed = round(time.perf_counter() - start_time, 3)
            log_id = str(uuid.uuid4())
            append_log({
                "event": "answer", "query_id": log_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "question": question,
                "retrieved_chunk_ids": [item["chunk_id"] for item in retrieved],
                "answer": answer, "response_time_seconds": elapsed,
                "feedback": None,
            })
            st.session_state.pending_feedback_id = log_id
            st.session_state.messages.append({
                "role": "assistant", "content": answer,
                "sources": retrieved, "query_id": log_id,
            })
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
            st.info("Check the API key, index, and internet connection, then try again.")
            st.session_state.messages.append({
                "role": "assistant", "content": f"Unable to answer: {exc}",
                "sources": retrieved,
            })
            st.rerun()

if st.session_state.pending_feedback_id:
    st.divider()
    st.write("Was this answer helpful?")
    col1, col2, _ = st.columns([1, 1, 5])
    for column, label, value in (
        (col1, "👍 Helpful", "helpful"),
        (col2, "👎 Not helpful", "not_helpful"),
    ):
        if column.button(label, key=f"feedback_{value}"):
            append_log({
                "event": "feedback",
                "query_id": st.session_state.pending_feedback_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "feedback": value,
            })
            st.session_state.pending_feedback_id = None
            st.success("Feedback recorded.")
