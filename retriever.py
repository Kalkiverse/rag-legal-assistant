"""Semantic retrieval over the saved legal-document index."""
from __future__ import annotations

from typing import Any
import numpy as np


def retrieve(question: str, model: Any, index: Any, chunks: list[dict],
             top_k: int = 4, threshold: float = 0.25) -> list[dict]:
    """Return the best chunks whose cosine similarity meets the threshold."""
    if not question or not question.strip() or index is None or not chunks:
        return []
    vector = model.encode(
        [question.strip()], convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False,
    )
    vector = np.asarray(vector, dtype="float32")
    scores, positions = index.search(vector, min(max(1, top_k), len(chunks)))
    results = []
    for score, position in zip(scores[0], positions[0]):
        if position < 0 or float(score) < threshold:
            continue
        result = dict(chunks[int(position)])
        result["score"] = float(score)
        results.append(result)
    return results
