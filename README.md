# RAG – Legal Assistant

A beginner-friendly Retrieval-Augmented Generation (RAG) mini project. An admin uploads
PDF/TXT legal documents, builds a FAISS vector index, and asks questions grounded in
those documents. The app displays retrieved source passages with document and page
information.

> **Important limitation:** an LLM can still produce unsupported text despite a strict
> prompt. This project reduces that risk with retrieval, source display, and a no-match
> fallback, but it is not a legally certified system. Review outputs before relying on
> them. It is an educational project, not legal advice.

## Folder structure

```text
rag-legal-assistant/
├── app.py
├── ingest.py
├── retriever.py
├── generator.py
├── config.py
├── evaluate.py
├── requirements.txt
├── .env.example
├── README.md
├── data/
├── index/
├── logs/
└── tests/
    └── test_rag.py
```

The `data`, `index`, and `logs` folders are created automatically if missing.

## Windows setup (Python 3.10+)

1. Install Python 3.10 or newer. During installation, enable **Add Python to PATH**.
2. Open Command Prompt or PowerShell and move into this project folder:

   ```powershell
   cd path\to\rag-legal-assistant
   ```

3. Create and activate a virtual environment:

   ```powershell
   py -3.10 -m venv .venv
   .venv\Scripts\activate
   ```

4. Upgrade pip and install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

   `faiss-cpu` and `sentence-transformers` may take a few minutes to install. The
   embedding model is downloaded the first time the app starts.

5. Get a Gemini API key from Google AI Studio. Copy `.env.example` to `.env`:

   ```powershell
   copy .env.example .env
   ```

   Open `.env` and replace `YOUR_GEMINI_API_KEY_HERE` with your key. Do not share
   the `.env` file or commit it to a public repository.

6. Start the app:

   ```powershell
   streamlit run app.py
   ```

7. In the browser, upload one or more PDF/TXT files in the sidebar, click **Save
   uploaded files**, then click **Build / Rebuild index**. Ask a question in the chat
   box after indexing finishes.

## How it works

1. **Ingestion:** PDFs are extracted page by page with `pypdf`; TXT files are treated
   as page 1. Basic repeated header/footer removal is applied across PDF pages.
2. **Chunking:** each page is split into 800-character chunks with 150-character overlap.
   A chunk never crosses a page boundary, so page citations remain clear.
3. **Embeddings:** `all-MiniLM-L6-v2` creates normalized vectors.
4. **Vector search:** FAISS `IndexFlatIP` computes inner product over normalized vectors,
   equivalent to cosine similarity.
5. **Answer:** the top matching passages are sent to Gemini. If no passage reaches the
   configured threshold, Gemini is not called and the exact not-found sentence is shown.

## Settings

Edit `config.py` to change chunk size, overlap, default top-k, similarity threshold,
embedding model, or default Gemini model. The sidebar allows top-k and threshold changes
without editing code. Set `GEMINI_MODEL` in `.env` to override the model.

## Logs

`logs/queries.jsonl` stores one JSON record for each answer, including the question,
retrieved chunk IDs, answer, response time, and an initially empty feedback value.
When a user clicks a feedback button, a second JSONL event is appended with the same
query ID and the feedback value.

## Evaluate retrieval

Create a CSV such as:

```csv
question,expected_pages,expected_doc
"What does the document say about bail?",3;4,CrPC_notes.pdf
"What is the appeal period?",12,Limitation_Act.pdf
```

Build the index first, then run:

```powershell
python evaluate.py evaluation.csv --k 4 --threshold 0.25
```

`expected_pages` is a semicolon-separated list of relevant page numbers. Precision@k
uses the requested k as its denominator; MRR is the reciprocal rank of the first
retrieved chunk matching the expected page (and expected document, if supplied).

## Run tests

```powershell
pytest -q
```

## Common errors

- **`GEMINI_API_KEY` missing:** confirm `.env` is in the same folder as `app.py`, and
  that it contains `GEMINI_API_KEY=...` with a valid key.
- **FAISS installation/import error:** use 64-bit Python 3.10+ in a fresh virtual
  environment, upgrade pip, then reinstall with `pip install --upgrade faiss-cpu`.
- **PDF has no extractable text:** it may be a scanned/image-only PDF. OCR is not part
  of this project; use a text-based PDF or convert it to searchable text before upload.

## Legal and security notes

This app is a learning prototype. Do not upload confidential case files or sensitive
personal information to an external LLM service unless you have permission and have
reviewed applicable privacy requirements. Gemini receives the retrieved passages in
the prompt. This app does not replace a lawyer or authoritative legal research.
