"""Read-only diagnostic: why does the faithfulness judge get truncated?

Run from the project root:  python -m evaluation.diagnose_judge
"""

import csv
import time
from pathlib import Path

from generation.rag_chain import client, MODEL_NAME
from retrieval.reranker import search_with_reranking
from evaluation.faithfulness import (
    JUDGE_MAX_COMPLETION_TOKENS,
    build_faithfulness_prompt,
)

EVAL_DIR = Path(__file__).resolve().parent

SYSTEM = (
    "You are a strict academic RAG faithfulness evaluator. "
    "Extract complete factual propositions. Split only when each resulting "
    "proposition is a complete exact span; never create fragments. "
    "Use PARTIALLY_SUPPORTED with exact supported_parts and unsupported_parts "
    "when a complete claim contains both supported and unsupported components. "
    "Evaluate each component conservatively. "
    "Use only supplied research-paper evidence. "
    "Return one valid JSON object with a claims array."
)


def retrieve(question):
    return search_with_reranking(
        query=question, candidate_k=30, top_k=6, paper_id=None
    )


def main():
    with open(EVAL_DIR / "evaluation_results.csv", encoding="utf-8") as file:
        rows = {row["question_id"]: row for row in csv.DictReader(file)}

    results = []

    for question_id in ("Q001", "Q005"):
        row = rows[question_id]
        chunks = retrieve(row["question"])
        prompt = build_faithfulness_prompt(row["answer"], chunks)

        # "medium" is the model default, so it matches current behaviour.
        for effort in ("medium", "low"):
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                max_completion_tokens=JUDGE_MAX_COMPLETION_TOKENS,
                extra_body={"reasoning_effort": effort},
            )
            choice = response.choices[0]
            content = choice.message.content or ""
            usage = response.usage.model_dump()
            details = usage.get("completion_tokens_details") or {}

            results.append(
                f"{question_id} effort={effort} "
                f"finish={choice.finish_reason} "
                f"prompt={usage.get('prompt_tokens')} "
                f"completion={usage.get('completion_tokens')} "
                f"reasoning={details.get('reasoning_tokens')} "
                f"content_chars={len(content)}"
            )

            output = EVAL_DIR / f"diag_{question_id}_{effort}.txt"
            output.write_text(content, encoding="utf-8")

            print(results[-1])
            print("Waiting 65 s for the per-minute token limit...")
            time.sleep(65)

    # Show the raw extracted text behind the failed Q002 quotation.
    print("\nQ002 raw chunk text:")
    for chunk in retrieve(rows["Q002"]["question"]):
        text = chunk.get("text", "")
        position = text.find("architecture that")
        if position != -1:
            start = max(position - 120, 0)
            print(chunk.get("page_number"), chunk.get("chunk_index"),
                  repr(text[start:position + 160]))

    print("\nSUMMARY")
    print("\n".join(results))


if __name__ == "__main__":
    main()