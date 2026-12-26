"""Read-only: how high do reranker scores go for in-scope and
out-of-scope questions?  Uses Gemini and Cohere, no Groq tokens.

Run from the project root:  python measure_scores.py
"""

import contextlib
import io
import time

from retrieval.reranker import search_with_reranking

QUERIES = {
    "IN": [
        "What architecture is used for automatic road extraction?",
        "What is the role of the ResNet-34 encoder?",
        "What is the Connectivity Attention Module in CoANet?",
        "Compare FCN and CoANet for road extraction",
        "strip convolution",
        "road segmentation satellite",
    ],
    "OUT": [
        "2D ultrasound images Breast",
        "breast cancer detection with deep learning",
        "brain tumor MRI segmentation",
        "transformer models for machine translation",
        "solar panel efficiency",
        "building extraction from satellite imagery",
    ],
}

results = []

for group, queries in QUERIES.items():
    for query in queries:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                chunks = search_with_reranking(
                    query=query, candidate_k=30, top_k=6, paper_id=None
                )
            scores = sorted(
                (c.get("rerank_score") or 0 for c in chunks), reverse=True
            )
            line = f"{group:3} {query[:55]:55} " + " ".join(
                f"{s:.3f}" for s in scores
            )
        except Exception as error:
            line = f"{group:3} {query[:55]:55} ERROR: {str(error)[:120]}"

        print(line)
        results.append(line)

        time.sleep(7)  # stay under per-minute API limits

with open("rerank_scores.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(results))
