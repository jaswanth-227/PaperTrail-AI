"""Re-judge one saved answer without regenerating it.

python -m evaluation.rejudge results_20261223_162502.csv Q003
"""

import csv
import sys
from pathlib import Path

from evaluation.faithfulness import evaluate_faithfulness
from retrieval.reranker import search_with_reranking


def main(filename: str, question_id: str):
    path = Path(__file__).resolve().parent / filename

    with open(path, encoding="utf-8", newline="") as file:
        row = next(
            r for r in csv.DictReader(file) if r["question_id"] == question_id
        )

    chunks = search_with_reranking(
        query=row["question"], candidate_k=30, top_k=6, paper_id=None
    )
    report = evaluate_faithfulness(row["answer"], chunks)

    print("\nStatus:", report["status"])
    print("Faithfulness:", report["faithfulness_score"])
    print("Strict:", report["strict_faithfulness_score"])

    for group in ("supported", "partially_supported",
                  "unsupported", "unverified"):
        for claim in report[f"{group}_claim_details"]:
            print(f"\n[{claim['verdict']}] {claim['claim']}")
            for item in claim["propositions"]:
                print("   -", item["supported"],
                      item["verification_method"], "| judge:",
                      item["verdict"], "| verifier:",
                      item.get("verifier_verdict", "not needed"),
                      "|", item["text"])
                if item.get("verification_reason"):
                    print("       reason:", item["verification_reason"])


if __name__ == "__main__":
    main(*sys.argv[1:3])