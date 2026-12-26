
def calculate_retrieval_metrics(
    retrieved_chunks: list,
    relevant_paper_id: str,
    supporting_pages: list,
    k: int = 6
) -> dict:
    """
    Evaluate retrieved chunks against expected paper
    and supporting page ground truth.

    A chunk is relevant only when:
    1. Its paper_id matches the expected paper.
    2. Its page_number is in supporting_pages.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if not relevant_paper_id:
        raise ValueError("relevant_paper_id is required")

    if not supporting_pages:
        raise ValueError("supporting_pages cannot be empty")

    retrieved = retrieved_chunks[:k]

    relevant_pages = set(supporting_pages)

    relevant_flags = []

    for chunk in retrieved:

        is_relevant = (
            chunk.get("paper_id") == relevant_paper_id
            and chunk.get("page_number") in relevant_pages
        )

        relevant_flags.append(is_relevant)

    relevant_retrieved = sum(relevant_flags)

    # Precision@K
    precision = relevant_retrieved / k

    # Recall@K at page level:
    # Count unique supporting pages retrieved.
    retrieved_relevant_pages = {
        chunk.get("page_number")
        for chunk in retrieved
        if (
            chunk.get("paper_id") == relevant_paper_id
            and chunk.get("page_number") in relevant_pages
        )
    }

    recall = (
        len(retrieved_relevant_pages) / len(relevant_pages)
    )

    # Reciprocal Rank
    reciprocal_rank = 0.0

    for rank, is_relevant in enumerate(
        relevant_flags,
        start=1
    ):
        if is_relevant:
            reciprocal_rank = 1 / rank
            break

    # Hit Rate
    hit_rate = int(relevant_retrieved > 0)

    # Expected paper retrieval
    expected_paper_found = any(
        chunk.get("paper_id") == relevant_paper_id
        for chunk in retrieved
    )

    # Supporting page retrieval
    supporting_page_hits = len(retrieved_relevant_pages)

    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "reciprocal_rank": round(reciprocal_rank, 4),
        "hit_rate_at_k": hit_rate,
        "expected_paper_found": expected_paper_found,
        "supporting_pages_found": supporting_page_hits,
        "total_supporting_pages": len(relevant_pages),
        "retrieved_relevant_chunks": relevant_retrieved,
        "retrieved_chunks": len(retrieved)
    }
