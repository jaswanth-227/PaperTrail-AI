import json
import csv
import re
import unicodedata
import shutil

from datetime import datetime
from pathlib import Path

from generation.rag_chain import generate_answer

from evaluation.faithfulness import evaluate_faithfulness

from evaluation.retrieval_metrics import calculate_retrieval_metrics


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "evaluation" / "test_questions.json"

RESULTS_PATH = BASE_DIR / "evaluation" / "evaluation_results.csv"

RETRIEVAL_K = 6


# --------------------------------------------------
# 2. Load evaluation dataset
# --------------------------------------------------

def load_test_dataset():
    """
    Load research questions from JSON.
    """

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if "test_cases" not in dataset:
        raise ValueError(
            "Invalid dataset: 'test_cases' key not found."
        )

    test_cases = dataset["test_cases"]

    # Validate retrieval ground truth.
    for test_case in test_cases:

        required_fields = [
            "id",
            "question",
            "relevant_paper_id",
            "supporting_pages"
        ]

        for field in required_fields:

            if field not in test_case:
                raise ValueError(
                    f"{test_case.get('id', 'Unknown')}: "
                    f"Missing required field '{field}'."
                )

    return test_cases


# --------------------------------------------------
# 3. Calculate keyword coverage
# --------------------------------------------------

def normalize_keyword_text(text: str) -> str:
    """
    Normalize text for robust keyword matching.

    Handles:
    - Uppercase/lowercase differences
    - Unicode hyphens and dashes
    - Hyphens, underscores and slashes
    - Punctuation differences
    - Extra whitespace
    """

    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()

    # Normalize different Unicode dash characters.
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)

    # Treat hyphens, underscores and slashes as spaces.
    text = re.sub(r"[-_/]", " ", text)

    # Remove remaining punctuation.
    text = re.sub(r"[^\w\s]", " ", text)

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text


def join_hyphens(text: str) -> str:
    """Remove hyphens and dashes that sit inside a word."""

    return re.sub(
        r"(?<=\w)[-\u2010-\u2015\u2212](?=\w)", "", str(text)
    )


def calculate_keyword_coverage(
    answer: str,
    expected_keywords: list
) -> dict:
    """
    Calculate the percentage of expected keywords
    present in the generated answer.

    Uses normalized phrase matching instead of
    strict substring matching.
    """

    if not expected_keywords:
        return {
            "matched_keywords": [],
            "missing_keywords": [],
            "keyword_coverage": 0.0
        }

    normalized_answer = normalize_keyword_text(answer)

    # Second form with hyphens removed, so "down-sampling" also
    # matches "downsampling".
    joined_answer = f" {normalize_keyword_text(join_hyphens(answer))} "

    # Add boundaries to avoid accidental partial matches.
    searchable_answer = f" {normalized_answer} "

    matched = []
    missing = []

    for keyword in expected_keywords:

        normalized_keyword = normalize_keyword_text(keyword)

        if not normalized_keyword:
            missing.append(keyword)
            continue

        searchable_keyword = f" {normalized_keyword} "

        joined_keyword = (
            f" {normalize_keyword_text(join_hyphens(keyword))} "
        )

        if (
            searchable_keyword in searchable_answer
            or joined_keyword in joined_answer
        ):
            matched.append(keyword)

        else:
            missing.append(keyword)

    coverage = (
        len(matched) / len(expected_keywords)
    ) * 100

    return {
        "matched_keywords": matched,
        "missing_keywords": missing,
        "keyword_coverage": round(coverage, 2)
    }


# --------------------------------------------------
# 4. Classify execution errors
# --------------------------------------------------

def classify_error(error: Exception) -> str:
    """
    Distinguish API failures from other errors.
    """

    status_code = getattr(error, "status_code", None)

    error_name = type(error).__name__.lower()

    error_message = str(error).lower()

    if (
        status_code == 429
        or "ratelimit" in error_name
        or "rate limit" in error_message
        or "too many requests" in error_message
    ):
        return "RATE_LIMITED"

    if (
        status_code in (500, 502, 503, 504)
        or "apistatus" in error_name
        or "apiconnection" in error_name
    ):
        return "API_ERROR"

    if (
        "timeout" in error_name
        or "connection" in error_name
    ):
        return "CONNECTION_ERROR"

    return "FAILED"


# --------------------------------------------------
# 5. Evaluate faithfulness separately
# --------------------------------------------------

# Faithfulness report fields copied into each result row.
FAITHFULNESS_FIELDS = [
    "total_claims",
    "supported_claims",
    "partially_supported_claims",
    "unsupported_claims",
    "unverified_claims",
    "total_claim_components",
    "supported_claim_components",
    "unverified_claim_components",
    "faithfulness_score",
    "strict_faithfulness_score",
    "proposition_support_rate",
    "score_lower_bound",
    "score_upper_bound"
]

# Nested values, stored in the CSV as JSON.
FAITHFULNESS_JSON_FIELDS = [
    "supported_claim_details",
    "partially_supported_claim_details",
    "unsupported_claim_details",
    "unverified_claim_details",
    "claim_coverage"
]


def empty_faithfulness(status: str, error: str = "") -> dict:
    report = {field: None for field in FAITHFULNESS_FIELDS}
    report.update({field: [] for field in FAITHFULNESS_JSON_FIELDS})
    report["claim_coverage"] = {}
    report["faithfulness_status"] = status
    report["faithfulness_error"] = error
    return report


def faithfulness_columns(report: dict) -> dict:
    columns = {field: report[field] for field in FAITHFULNESS_FIELDS}

    for field in FAITHFULNESS_JSON_FIELDS:
        columns[field] = json.dumps(report[field], ensure_ascii=False)

    columns["faithfulness_status"] = report["faithfulness_status"]
    columns["faithfulness_error"] = report["faithfulness_error"]

    return columns


def run_faithfulness_evaluation(
    answer: str,
    retrieved_chunks: list
) -> dict:
    """
    Evaluate whether generated claims are supported by the retrieved
    context. A failure here does not invalidate the RAG execution.
    """

    if not retrieved_chunks:
        return empty_faithfulness("NO_CONTEXT")

    try:
        report = evaluate_faithfulness(
            answer=answer,
            retrieved_chunks=retrieved_chunks
        )

        result = empty_faithfulness(report["status"])

        for field in FAITHFULNESS_FIELDS + FAITHFULNESS_JSON_FIELDS:
            source = (
                "unsupported_claims_count"
                if field == "unsupported_claims" else field
            )
            result[field] = report[source]

        return result

    except Exception as error:

        print("\nFaithfulness Evaluation Error:", error)

        return empty_faithfulness("EVALUATION_FAILED", str(error))


# --------------------------------------------------
# 6. Evaluate one research question
# --------------------------------------------------

def evaluate_question(test_case: dict) -> dict:
    """
    Run PaperTrail AI for one test question.

    Metrics:
    - Precision@K
    - Recall@K
    - MRR
    - Hit Rate@K
    - Expected Paper Retrieval
    - Supporting Page Retrieval
    - Keyword Coverage
    - Citation Validity
    - Citation Coverage
    - Faithfulness

    Failed RAG executions are recorded separately.
    """

    question_id = test_case["id"]
    question = test_case["question"]

    expected_keywords = test_case.get(
        "expected_keywords", []
    )

    print("\n" + "=" * 70)
    print(f"Evaluating {question_id}")
    print("=" * 70)

    print("Question:", question)

    try:

        # Step 1: Generate answer using complete RAG pipeline.

        result = generate_answer(question)

        answer = result["answer"]

        retrieved_chunks = result.get(
            "retrieved_chunks", []
        )

        # Step 2: Calculate keyword coverage.

        keyword_report = calculate_keyword_coverage(
            answer=answer,
            expected_keywords=expected_keywords
        )

        # Step 3: Get citation validation report.

        citation_report = result["citation_report"]

        # Step 4: Evaluate retrieval quality.

        retrieval_report = calculate_retrieval_metrics(
            retrieved_chunks=retrieved_chunks,
            relevant_paper_id=test_case["relevant_paper_id"],
            supporting_pages=test_case["supporting_pages"],
            k=RETRIEVAL_K
        )

        # Step 5: Evaluate faithfulness.

        faithfulness_report = run_faithfulness_evaluation(
            answer=answer,
            retrieved_chunks=retrieved_chunks
        )

        # Step 6: Prepare evaluation result.

        evaluation_result = {
            "question_id": question_id,
            "question": question,

            # Retrieval metrics.
            "precision_at_6": retrieval_report[
                "precision_at_k"
            ],

            "recall_at_6": retrieval_report[
                "recall_at_k"
            ],

            "mrr": retrieval_report[
                "reciprocal_rank"
            ],

            "hit_rate_at_6": retrieval_report[
                "hit_rate_at_k"
            ],

            "expected_paper_found": retrieval_report[
                "expected_paper_found"
            ],

            "supporting_pages_found": retrieval_report[
                "supporting_pages_found"
            ],

            "total_supporting_pages": retrieval_report[
                "total_supporting_pages"
            ],

            "retrieved_relevant_chunks": retrieval_report[
                "retrieved_relevant_chunks"
            ],

            # Keyword metrics.
            "keyword_coverage": keyword_report[
                "keyword_coverage"
            ],

            "total_keywords": len(expected_keywords),

            "matched_keywords": len(
                keyword_report["matched_keywords"]
            ),

            "missing_keywords": ", ".join(
                keyword_report["missing_keywords"]
            ),

            # Citation validity.
            "total_citations": citation_report[
                "total_citations"
            ],

            "valid_citations": citation_report[
                "valid_citations"
            ],

            "citation_validity": citation_report[
                "citation_validity"
            ],

            "citation_status": citation_report[
                "status"
            ],

            # Structural citation coverage.
            "total_paragraphs": citation_report[
                "total_paragraphs"
            ],

            "cited_paragraphs": citation_report[
                "cited_paragraphs"
            ],

            "citation_coverage": citation_report[
                "citation_coverage"
            ],

            "uncited_paragraphs": json.dumps(
                citation_report["uncited_paragraphs"],
                ensure_ascii=False
            ),

            # Faithfulness metrics.
            **faithfulness_columns(faithfulness_report),

            # Execution information.
            "execution_status": "SUCCESS",

            "error_type": "",
            "error_message": "",

            "answer": answer
        }

        # Step 7: Display individual evaluation results.

        print("\nRetrieval Evaluation")

        print(
            "Precision@6:",
            str(round(
                retrieval_report["precision_at_k"] * 100, 2
            )) + "%"
        )

        print(
            "Recall@6:",
            str(round(
                retrieval_report["recall_at_k"] * 100, 2
            )) + "%"
        )

        print(
            "MRR:",
            retrieval_report["reciprocal_rank"]
        )

        print(
            "Hit Rate@6:",
            retrieval_report["hit_rate_at_k"]
        )

        print(
            "Expected Paper Found:",
            retrieval_report["expected_paper_found"]
        )

        print(
            "Supporting Pages:",
            f'{retrieval_report["supporting_pages_found"]}/'
            f'{retrieval_report["total_supporting_pages"]}'
        )

        print("\nAnswer Evaluation")

        print(
            "Keyword Coverage:",
            str(evaluation_result["keyword_coverage"]) + "%"
        )

        print(
            "Citation Validity:",
            str(evaluation_result["citation_validity"]) + "%"
        )

        print(
            "Citation Coverage:",
            str(evaluation_result["citation_coverage"]) + "%"
        )

        if evaluation_result["faithfulness_score"] is not None:

            print(
                "Faithfulness:",
                str(evaluation_result["faithfulness_score"]) + "%"
            )

        else:

            print(
                "Faithfulness:",
                evaluation_result["faithfulness_status"]
            )

        print(
            "Citation Status:",
            evaluation_result["citation_status"]
        )

        print(
            "Faithfulness Status:",
            evaluation_result["faithfulness_status"]
        )

        print(
            "Execution Status:",
            evaluation_result["execution_status"]
        )

        if keyword_report["missing_keywords"]:

            print(
                "Missing Keywords:",
                keyword_report["missing_keywords"]
            )

        if faithfulness_report["faithfulness_status"] == "INCONCLUSIVE":

            print(
                "Score range (unverified):",
                faithfulness_report["score_lower_bound"], "to",
                faithfulness_report["score_upper_bound"]
            )

        if faithfulness_report["unsupported_claim_details"]:

            print("\nUnsupported Claims:")

            for claim in faithfulness_report[
                "unsupported_claim_details"
            ]:

                print("-", claim["claim"])

        return evaluation_result

    except Exception as error:

        error_type = classify_error(error)

        print("\nEvaluation Error:", error)
        print("Error Type:", error_type)

        return {
            "question_id": question_id,
            "question": question,

            # Retrieval metrics.
            "precision_at_6": None,
            "recall_at_6": None,
            "mrr": None,
            "hit_rate_at_6": None,
            "expected_paper_found": None,
            "supporting_pages_found": None,
            "total_supporting_pages": None,
            "retrieved_relevant_chunks": None,

            # Keyword metrics.
            "keyword_coverage": None,
            "total_keywords": len(expected_keywords),
            "matched_keywords": None,
            "missing_keywords": "",

            # Citation metrics.
            "total_citations": None,
            "valid_citations": None,
            "citation_validity": None,
            "citation_status": "NOT_EVALUATED",

            "total_paragraphs": None,
            "cited_paragraphs": None,
            "citation_coverage": None,
            "uncited_paragraphs": "[]",

            # Faithfulness metrics.
            **faithfulness_columns(empty_faithfulness("NOT_EVALUATED")),

            # Execution information.
            "execution_status": error_type,

            "error_type": error_type,
            "error_message": str(error),

            "answer": ""
        }


# --------------------------------------------------
# 7. Save evaluation results
# --------------------------------------------------

def save_results(results: list):
    """
    Save evaluation results to CSV.
    """

    if not results:

        print("\nNo evaluation results to save.")
        return

    fieldnames = [
        "question_id",
        "question",

        # Retrieval metrics.
        "precision_at_6",
        "recall_at_6",
        "mrr",
        "hit_rate_at_6",
        "expected_paper_found",
        "supporting_pages_found",
        "total_supporting_pages",
        "retrieved_relevant_chunks",

        # Keyword metrics.
        "keyword_coverage",
        "total_keywords",
        "matched_keywords",
        "missing_keywords",

        # Citation metrics.
        "total_citations",
        "valid_citations",
        "citation_validity",
        "citation_status",
        "total_paragraphs",
        "cited_paragraphs",
        "citation_coverage",
        "uncited_paragraphs",

        # Faithfulness metrics.
        *FAITHFULNESS_FIELDS,
        "faithfulness_status",
        "faithfulness_error",
        *FAITHFULNESS_JSON_FIELDS,

        # Execution information.
        "execution_status",
        "error_type",
        "error_message",

        "answer"
    ]

    with open(
        RESULTS_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    # Keep a dated copy so a later run cannot overwrite these results.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = RESULTS_PATH.with_name(f"results_{stamp}.csv")
    shutil.copyfile(RESULTS_PATH, archive)

    print("\nResults saved to:", RESULTS_PATH)
    print("Dated copy:", archive)


# --------------------------------------------------
# 8. Calculate overall evaluation summary
# --------------------------------------------------

def print_summary(results: list):
    """
    Display aggregate evaluation metrics.

    Failed RAG executions are excluded from
    answer-quality metric calculations.
    """

    successful = [
        result
        for result in results
        if result["execution_status"] == "SUCCESS"
    ]

    failed = [
        result
        for result in results
        if result["execution_status"] != "SUCCESS"
    ]

    total_cases = len(results)
    successful_count = len(successful)
    failed_count = len(failed)

    print("\n" + "=" * 70)
    print("PAPERTRAIL AI - EVALUATION SUMMARY")
    print("=" * 70)

    print("Total Test Cases:", total_cases)
    print("Successful:", successful_count)
    print("Failed:", failed_count)

    if total_cases > 0:

        completion_rate = (
            successful_count / total_cases
        ) * 100

        print(
            "Evaluation Completion Rate:",
            str(round(completion_rate, 2)) + "%"
        )

    # --------------------------------------------------
    # Retrieval quality summary
    # --------------------------------------------------

    retrieval_reports = [
        result
        for result in successful
        if (
            result["precision_at_6"] is not None
            and result["recall_at_6"] is not None
            and result["mrr"] is not None
            and result["hit_rate_at_6"] is not None
        )
    ]

    if retrieval_reports:

        avg_precision = sum(
            result["precision_at_6"]
            for result in retrieval_reports
        ) / len(retrieval_reports)

        avg_recall = sum(
            result["recall_at_6"]
            for result in retrieval_reports
        ) / len(retrieval_reports)

        avg_mrr = sum(
            result["mrr"]
            for result in retrieval_reports
        ) / len(retrieval_reports)

        avg_hit_rate = sum(
            result["hit_rate_at_6"]
            for result in retrieval_reports
        ) / len(retrieval_reports)

        expected_paper_hits = sum(
            bool(result["expected_paper_found"])
            for result in retrieval_reports
        )

        total_page_hits = sum(
            result["supporting_pages_found"]
            for result in retrieval_reports
        )

        total_expected_pages = sum(
            result["total_supporting_pages"]
            for result in retrieval_reports
        )

        print("\nRetrieval Quality Summary")

        print(
            "Average Precision@6:",
            str(round(avg_precision * 100, 2)) + "%"
        )

        print(
            "Average Recall@6:",
            str(round(avg_recall * 100, 2)) + "%"
        )

        print(
            "Mean Reciprocal Rank:",
            round(avg_mrr, 4)
        )

        print(
            "Hit Rate@6:",
            str(round(avg_hit_rate * 100, 2)) + "%"
        )

        print(
            "Expected Paper Retrieval:",
            f"{expected_paper_hits}/{len(retrieval_reports)}"
        )

        print(
            "Supporting Page Coverage:",
            f"{total_page_hits}/{total_expected_pages}"
        )

    else:

        print("\nRetrieval Quality Summary: N/A")

    # --------------------------------------------------
    # Average keyword coverage
    # --------------------------------------------------

    keyword_reports = [
        result
        for result in successful
        if result["keyword_coverage"] is not None
    ]

    if keyword_reports:

        avg_keyword_coverage = sum(
            result["keyword_coverage"]
            for result in keyword_reports
        ) / len(keyword_reports)

        print(
            "\nAverage Keyword Coverage:",
            str(round(avg_keyword_coverage, 2)) + "%"
        )

    else:

        print("\nAverage Keyword Coverage: N/A")

    # --------------------------------------------------
    # Pooled citation validity
    # --------------------------------------------------

    citation_reports = [
        result
        for result in successful
        if (
            result["total_citations"] is not None
            and result["total_citations"] > 0
        )
    ]

    if citation_reports:

        total_citations = sum(
            result["total_citations"]
            for result in citation_reports
        )

        valid_citations = sum(
            result["valid_citations"]
            for result in citation_reports
        )

        citation_validity = (
            valid_citations / total_citations
        ) * 100

        print("\nTotal Citations:", total_citations)
        print("Valid Citations:", valid_citations)

        print(
            "Overall Citation Validity:",
            str(round(citation_validity, 2)) + "%"
        )

    else:

        print("\nOverall Citation Validity: N/A")

    # --------------------------------------------------
    # Pooled paragraph-level citation coverage
    # --------------------------------------------------

    coverage_reports = [
        result
        for result in successful
        if (
            result["total_paragraphs"] is not None
            and result["total_paragraphs"] > 0
            and result["cited_paragraphs"] is not None
        )
    ]

    if coverage_reports:

        total_paragraphs = sum(
            result["total_paragraphs"]
            for result in coverage_reports
        )

        cited_paragraphs = sum(
            result["cited_paragraphs"]
            for result in coverage_reports
        )

        overall_citation_coverage = (
            cited_paragraphs / total_paragraphs
        ) * 100

        print("\nTotal Answer Paragraphs:", total_paragraphs)
        print("Cited Paragraphs:", cited_paragraphs)

        print(
            "Overall Citation Coverage:",
            str(round(overall_citation_coverage, 2)) + "%"
        )

    else:

        print("\nOverall Citation Coverage: N/A")

    # --------------------------------------------------
    # Average faithfulness
    # --------------------------------------------------

    faithfulness_reports = [
        result
        for result in successful
        if (
            result["faithfulness_status"] == "EVALUATED"
            and result["faithfulness_score"] is not None
        )
    ]

    if faithfulness_reports:

        avg_faithfulness = sum(
            result["faithfulness_score"]
            for result in faithfulness_reports
        ) / len(faithfulness_reports)

        print(
            "\nAverage Faithfulness:",
            str(round(avg_faithfulness, 2)) + "%"
        )

        avg_strict = sum(
            result["strict_faithfulness_score"]
            for result in faithfulness_reports
        ) / len(faithfulness_reports)

        print(
            "Average Strict Faithfulness:",
            str(round(avg_strict, 2)) + "%"
        )

    else:

        print("\nAverage Faithfulness: N/A")

    # Always shown, even when no average can be calculated.
    completed = len(faithfulness_reports)

    print(
        "Faithfulness Evaluated / Successful Executions:",
        f"{completed}/{successful_count}"
    )

    print(
        "Faithfulness Evaluated / Total Test Cases:",
        f"{completed}/{total_cases}"
    )

    for label, status in (
        ("Inconclusive", "INCONCLUSIVE"),
        ("Without Claims", "NO_CLAIMS"),
        ("Without Context", "NO_CONTEXT")
    ):
        print(
            f"Faithfulness {label}:",
            sum(r["faithfulness_status"] == status for r in successful)
        )

    # Report faithfulness evaluation failures separately.

    faithfulness_failures = [
        result
        for result in successful
        if result["faithfulness_status"] == "EVALUATION_FAILED"
    ]

    print(
        "Faithfulness Evaluation Failures:",
        len(faithfulness_failures)
    )

    # --------------------------------------------------
    # Display failed RAG executions
    # --------------------------------------------------

    if failed:

        print("\nFailed Test Cases:")

        for result in failed:

            print(
                f"{result['question_id']}: "
                f"{result['execution_status']}"
            )

            print(
                "Error:",
                result["error_message"]
            )

    print("=" * 70)


# --------------------------------------------------
# 9. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    try:

        test_cases = load_test_dataset()

        print("\nPAPERTRAIL AI - RAG EVALUATION")

        print("Total Test Cases:", len(test_cases))

        print("Retrieval Evaluation K:", RETRIEVAL_K)

        results = []

        for test_case in test_cases:

            result = evaluate_question(test_case)

            results.append(result)

        # Save detailed results.

        save_results(results)

        # Display aggregate evaluation metrics.

        print_summary(results)

    except Exception as error:

        print("\nEvaluation Framework Error:", error)