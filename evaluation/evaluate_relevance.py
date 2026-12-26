"""Does the app answer what its library covers and refuse the rest?

python -m evaluation.evaluate_relevance

Nothing is searched online or downloaded. The labels assume the library
holds the road-extraction and breast-ultrasound papers.
"""

import contextlib
import csv
import io
import time
from pathlib import Path

from retrieval.relevance import assess_relevance
from retrieval.reranker import search_with_reranking

# (question, should the library answer it?)
CASES = [
    ("What architecture is used for automatic road extraction?", True),
    ("What is the role of the ResNet-34 encoder?", True),
    ("What is the Connectivity Attention Module in CoANet?", True),
    ("Compare FCN and CoANet for road extraction", True),
    ("What methods are used for breast ultrasound image segmentation?", True),
    ("What is the BUSIS benchmark?", True),
    ("transformer models for machine translation", False),
    ("solar panel efficiency", False),
    ("brain tumor MRI segmentation", False),
    ("building extraction from satellite imagery", False),
    ("What did it cost to collect the DeepGlobe road dataset?", False),
    ("How does CoANet perform on breast ultrasound images?", False),
]

OUTPUT = Path(__file__).resolve().parent / "relevance_results.csv"


def summarise(rows: list) -> dict:
    """Percentages over the cases that ran without an error."""

    def rate(wanted):
        group = [r for r in rows if r["expected"] in wanted and not r["error"]]
        right = sum(r["correct"] for r in group)
        return (f"{right}/{len(group)} "
                f"({100 * right / len(group):.1f}%)") if group else "N/A"

    return {
        "Answerable questions accepted": rate({True}),
        "Unanswerable questions rejected": rate({False}),
        "Overall decision accuracy": rate({True, False}),
        "Errors": sum(bool(r["error"]) for r in rows),
    }


def run_case(question: str, expected: bool) -> dict:
    row = {"question": question, "expected": expected, "verdict": "",
           "best_score": "", "reason": "", "correct": False, "error": ""}

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            chunks = search_with_reranking(
                query=question, candidate_k=30, top_k=6, paper_id=None
            )
            result = assess_relevance(question, chunks)

        row.update(
            verdict=result["verdict"],
            best_score=round(result["best_score"], 3),
            reason=result["reason"],
            # The app answers only when the verdict is SUFFICIENT.
            correct=(result["verdict"] == "SUFFICIENT") == expected
        )
    except Exception as error:
        row["error"] = str(error)[:200]

    return row


def main():
    rows = []

    for question, expected in CASES:
        row = run_case(question, expected)
        rows.append(row)

        mark = "ERROR" if row["error"] else "OK" if row["correct"] else "WRONG"
        print(f"{mark:5} {row['verdict']:10} {row['best_score']!s:6} {question}")

        time.sleep(20)  # stay under per-minute limits

    with open(OUTPUT, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nRELEVANCE DECISION SUMMARY")
    for name, value in summarise(rows).items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
