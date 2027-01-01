"""Check the library first; search online only when it cannot answer."""

import logging

from evaluation.faithfulness import evaluate_faithfulness
from generation.rag_chain import generate_answer
from research.auto_ingest import find_papers, ingest_papers, library_titles, stored_chunks
from retrieval.relevance import assess_relevance
from retrieval.reranker import search_with_reranking

log = logging.getLogger("papertrail")


def check_library(question: str) -> tuple:
    try:
        chunks = search_with_reranking(
            query=question, candidate_k=30, top_k=6, paper_id=None
        )
    except Exception:
        # A new install has no library; any other failure is real.
        if stored_chunks():
            raise
        chunks = []
    return chunks, assess_relevance(question, chunks)


def answer_from(question: str, chunks: list, outcome: dict,
                check_faithfulness: bool) -> dict:
    result = generate_answer(question, retrieved_chunks=chunks)
    outcome.update(status="ANSWERED", result=result)

    if check_faithfulness:
        try:
            outcome["faithfulness"] = evaluate_faithfulness(
                result["answer"], result["retrieved_chunks"]
            )
        except Exception as error:
            outcome["faithfulness_error"] = str(error)

    return outcome


def ask(question: str, discover: bool = True,
        check_faithfulness: bool = False, notify=print) -> dict:
    """
    Status is one of ANSWERED, NOT_IN_LIBRARY, SEARCH_FAILED,
    NO_PAPERS_FOUND, NO_FULL_TEXT or STILL_INSUFFICIENT.
    """

    notify("Searching your library...")
    chunks, assessment = check_library(question)
    log.info("Library check: %s", assessment)

    outcome = {"assessment": assessment, "papers": [], "errors": []}

    if assessment["verdict"] == "SUFFICIENT":
        notify("Writing the answer...")
        return answer_from(question, chunks, outcome, check_faithfulness)

    outcome["library"] = library_titles()
    # Kept separately: "assessment" is replaced by the second check.
    outcome["first_reason"] = assessment["reason"]

    if not discover:
        outcome["status"] = "NOT_IN_LIBRARY"
        return outcome

    notify("Your library cannot answer this. Searching research databases...")
    papers, errors = find_papers(question)
    outcome.update(papers=papers, errors=errors)

    if not papers:
        # With a failed source we cannot say that nothing exists.
        outcome["status"] = "SEARCH_FAILED" if errors else "NO_PAPERS_FOUND"
        return outcome

    notify("Downloading and indexing accessible PDFs...")
    added = ingest_papers(papers, notify)

    already = any(p["status"] == "Already in your library" for p in papers)

    if not added and not already:
        outcome["status"] = "NO_FULL_TEXT"
        return outcome

    notify("Checking the updated library...")
    chunks, outcome["assessment"] = check_library(question)

    if outcome["assessment"]["verdict"] != "SUFFICIENT":
        outcome["status"] = "STILL_INSUFFICIENT"
        return outcome

    notify("Writing the answer...")
    return answer_from(question, chunks, outcome, check_faithfulness)
