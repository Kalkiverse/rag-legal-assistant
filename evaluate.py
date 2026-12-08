"""Evaluate retrieval using a CSV with question, expected_pages, and optional expected_doc."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL_NAME
from ingest import load_saved_index
from retriever import retrieve


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG retriever with a CSV file.")
    parser.add_argument("csv_file", help="CSV columns: question, expected_pages; optional expected_doc")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()

    index, chunks = load_saved_index()
    if index is None:
        raise SystemExit("No saved index. Run the app and build the index first.")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    precisions, reciprocal_ranks = [], []

    with Path(args.csv_file).open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise SystemExit("The evaluation CSV has no data rows.")

    for row in rows:
        question = row["question"].strip()
        expected_pages = {
            int(value.strip()) for value in row.get("expected_pages", "").split(";")
            if value.strip()
        }
        expected_doc = row.get("expected_doc", "").strip()
        results = retrieve(question, model, index, chunks, args.k, args.threshold)
        relevant = [
            i for i, item in enumerate(results, start=1)
            if item["page_no"] in expected_pages
            and (not expected_doc or item["doc_name"] == expected_doc)
        ]
        precision = len(relevant) / args.k
        reciprocal_rank = 1 / relevant[0] if relevant else 0.0
        precisions.append(precision)
        reciprocal_ranks.append(reciprocal_rank)
        print(f"Q: {question}\n  Precision@{args.k}: {precision:.3f} | MRR: {reciprocal_rank:.3f}")

    print(f"\nMean Precision@{args.k}: {sum(precisions) / len(precisions):.3f}")
    print(f"Mean Reciprocal Rank (MRR): {sum(reciprocal_ranks) / len(reciprocal_ranks):.3f}")


if __name__ == "__main__":
    main()
