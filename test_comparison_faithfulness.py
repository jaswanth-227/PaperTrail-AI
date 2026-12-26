
import json
from pathlib import Path

from generation.rag_chain import generate_answer
from evaluation.faithfulness import evaluate_faithfulness


def save_retrieved_chunks(retrieved_chunks):
    """Save retrieved chunks for manual inspection."""

    output_path = Path(
        "test_results/comparison_retrieved_chunks.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            retrieved_chunks,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    print(f"\nRetrieved chunks saved to: {output_path}")


def main():

    query = "Compare FCN and CoANet architectures for road extraction."

    print("\n" + "=" * 75)
    print("COMPARISON RAG + FAITHFULNESS EVALUATION")
    print("=" * 75)

    # --------------------------------------------------
    # 1. Generate RAG answer
    # --------------------------------------------------

    print("\nSTEP 1: Generating RAG answer...")

    result = generate_answer(query)

    answer = result["answer"]
    retrieved_chunks = result["retrieved_chunks"]

    print("\nGenerated answer successfully.")
    print("Retrieved chunks:", len(retrieved_chunks))

    # --------------------------------------------------
    # 2. Save retrieved chunks
    # --------------------------------------------------

    print("\nSTEP 2: Saving retrieved chunks...")

    save_retrieved_chunks(retrieved_chunks)

    # --------------------------------------------------
    # 3. Display generated answer
    # --------------------------------------------------

    print("\nGENERATED ANSWER")
    print("=" * 75)
    print(answer)

    # --------------------------------------------------
    # 4. Evaluate faithfulness
    # --------------------------------------------------

    print("\nSTEP 3: Evaluating faithfulness...")

    report = evaluate_faithfulness(
        answer=answer,
        retrieved_chunks=retrieved_chunks
    )

    # --------------------------------------------------
    # 5. Display evaluation summary
    # --------------------------------------------------

    print("\nFAITHFULNESS EVALUATION REPORT")
    print("=" * 75)

    print("Total Claims:", report["total_claims"])

    print("Supported Claims:", report["supported_claims"])

    print(
        "Unsupported Claims:",
        report["unsupported_claims_count"]
    )

    print(
        "Faithfulness Score:",
        (
            f'{report["faithfulness_score"]}%'
            if report["faithfulness_score"] is not None
            else "N/A"
        )
    )

    print("Status:", report["status"])

    # --------------------------------------------------
    # 6. Display supported claims
    # --------------------------------------------------

    print("\nSUPPORTED CLAIMS")
    print("=" * 75)

    for index, claim in enumerate(
        report["supported_claim_details"],
        start=1
    ):

        print(f"\n{index}. {claim['claim']}")
        print("Evidence:", claim["evidence"])

    # --------------------------------------------------
    # 7. Display unsupported claims
    # --------------------------------------------------

    print("\nUNSUPPORTED CLAIMS")
    print("=" * 75)

    for index, claim in enumerate(
        report["unsupported_claim_details"],
        start=1
    ):

        print(f"\n{index}. {claim['claim']}")
        print("Evidence:", claim["evidence"])

    # --------------------------------------------------
    # 8. Final result
    # --------------------------------------------------

    print("\nFINAL SUMMARY")
    print("=" * 75)

    if report["status"] == "EVALUATED":

        print(
            f"Faithfulness: {report['faithfulness_score']}%"
        )

        print(
            f"Supported: {report['supported_claims']}"
            f"/{report['total_claims']}"
        )

        print(
            f"Unsupported: {report['unsupported_claims_count']}"
        )

    else:
        print("Faithfulness evaluation was not completed.")

    print("=" * 75)


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nEvaluation Error:", error)
