"""Basic unit tests for chunking and the no-retrieval fallback."""
from ingest import chunk_text
from generator import answer_question
from config import NOT_FOUND


def test_chunking_overlap_and_reconstruction():
    text = "abcdefghij" * 20
    chunks = chunk_text(text, chunk_size=50, overlap=10)
    assert len(chunks) > 1
    assert all(len(chunk) <= 50 for chunk in chunks)
    assert chunks[0][-10:] == chunks[1][:10]


def test_empty_text_returns_no_chunks():
    assert chunk_text("   ") == []


def test_not_found_does_not_call_llm():
    class NeverCallClient:
        class Models:
            def generate_content(self, **kwargs):
                raise AssertionError("LLM must not be called when there are no passages.")
        models = Models()

    assert answer_question("What is the limitation period?", [], NeverCallClient()) == NOT_FOUND
