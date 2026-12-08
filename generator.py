"""Grounded answer generation using the official Google Gen AI SDK."""
from __future__ import annotations

from typing import Any
from config import GEMINI_API_KEY, GEMINI_MODEL, NOT_FOUND, TEMPERATURE


def build_prompt(question: str, passages: list[dict]) -> str:
    """Build a strict prompt containing only the retrieved document passages."""
    numbered = []
    for number, item in enumerate(passages, start=1):
        numbered.append(
            f'[{number}] Document: {item["doc_name"]}; page: {item["page_no"]}\n'
            f'{item["text"]}'
        )
    context = "\n\n".join(numbered)
    return f"""You are a careful legal INFORMATION assistant, not a lawyer.
Use ONLY the text in the numbered passages below. Do not use outside knowledge,
assumptions, or facts not stated in those passages. Answer in simple language.
Cite every factual legal claim using the passage labels, for example [1] or [2].
If the passages do not contain enough information to answer the question, reply
with exactly this sentence and nothing else:
{NOT_FOUND}

NUMBERED PASSAGES:
{context}

QUESTION:
{question}

Answer:"""


def answer_question(question: str, passages: list[dict], client: Any | None = None) -> str:
    """Generate an answer; skip the LLM entirely when retrieval found no evidence."""
    if not passages:
        return NOT_FOUND
    if client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError(
                "Gemini API key is missing. Add GEMINI_API_KEY to your .env file."
            )
        try:
            from google import genai
            client = genai.Client(api_key=GEMINI_API_KEY)
        except Exception as exc:
            raise RuntimeError(f"Could not initialize Gemini: {exc}") from exc
    prompt = build_prompt(question, passages)
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={"temperature": TEMPERATURE},
        )
        answer = (getattr(response, "text", None) or "").strip()
        return answer if answer else NOT_FOUND
    except Exception as exc:
        raise RuntimeError(f"Gemini request failed: {exc}") from exc
