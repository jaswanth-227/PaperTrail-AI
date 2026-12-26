
import re

from collections import defaultdict

from retrieval.dense_retriever import dense_search

from retrieval.bm25_retriever import (
    load_chunks,
    build_bm25_index,
    bm25_search
)


RRF_K = 60


# Comparison-query indicators
COMPARISON_PATTERNS = [
    r"\bcompare\b",
    r"\bcomparison\b",
    r"\bcontrast\b",
    r"\bdifferences?\b",
    r"\bsimilarities\b",
    r"\bversus\b",
    r"\bvs\.?\b",
    r"\bcompared with\b",
    r"\bcompared to\b",
    r"\bboth papers\b",
    r"\bacross papers\b",
    r"\bbetween\b"
]


# Words excluded when generating title abbreviations
STOP_WORDS = {
    "for", "the", "of", "and", "in", "on", "a", "an",
    "with", "from", "to", "using", "based"
}


def is_comparison_query(query: str) -> bool:
    """Determine whether the query requests a comparison."""

    query = query.lower()

    return any(
        re.search(pattern, query)
        for pattern in COMPARISON_PATTERNS
    )


def normalize_text(text: str) -> str:
    """Normalize text for title and abbreviation matching."""

    return re.sub(
        r"[^a-z0-9]+",
        " ",
        str(text).lower()
    ).strip()


def generate_title_abbreviation(title: str) -> str:
    """
    Generate an abbreviation from the meaningful words
    at the beginning of a research-paper title.

    Example:
    Fully Convolutional Network for Automatic...
    -> FCN
    """

    words = normalize_text(title).split()

    meaningful_words = [
        word for word in words
        if word not in STOP_WORDS
    ]

    if len(meaningful_words) < 2:
        return ""

    # Use the first three meaningful words.
    return "".join(
        word[0] for word in meaningful_words[:3]
    ).upper()


def discover_papers(chunks: list) -> dict:
    """
    Discover unique papers from stored Qdrant metadata.

    Returns:
        {
            paper_id: {
                "title": ...,
                "aliases": [...]
            }
        }
    """

    papers = {}

    for chunk in chunks:

        paper_id = chunk.get("paper_id")

        title = (
            chunk.get("paper_title")
            or chunk.get("title")
        )

        if not paper_id or not title:
            continue

        if paper_id not in papers:

            abbreviation = generate_title_abbreviation(
                title
            )

            aliases = {
                normalize_text(title),
                normalize_text(abbreviation)
            }

            # Include the first title word as an alias
            first_word = normalize_text(title).split()

            if first_word:
                aliases.add(first_word[0])

            papers[paper_id] = {
                "title": title,
                "aliases": aliases
            }

    return papers


def identify_comparison_papers(
    query: str,
    papers: dict
) -> list:
    """
    Identify papers explicitly mentioned in a query.

    Uses paper titles and title-derived abbreviations.
    Does not depend on hardcoded paper IDs.
    """

    normalized_query = normalize_text(query)
    query_tokens = set(normalized_query.split())

    identified = []

    for paper_id, metadata in papers.items():

        title = metadata["title"]

        title_normalized = normalize_text(title)

        abbreviation = generate_title_abbreviation(
            title
        ).lower()

        title_first_word = title_normalized.split()[0]

        # Exact title mention
        title_match = (
            title_normalized in normalized_query
        )

        # Abbreviation mention, e.g. FCN
        abbreviation_match = (
            abbreviation
            and abbreviation.lower() in query_tokens
        )

        # Name mention, e.g. CoANet
        name_match = (
            title_first_word in query_tokens
        )

        if title_match or abbreviation_match or name_match:

            identified.append(paper_id)

    return identified


def get_chunk_id(result: dict) -> tuple:
    """Generate unique chunk identity."""

    paper_identity = (
        result.get("paper_id")
        or result.get("doi")
        or result.get("title")
        or result.get("paper_title")
        or "unknown_paper"
    )

    return (
        str(paper_identity).strip().lower(),
        result.get("page_number"),
        result.get("chunk_index")
    )


def reciprocal_rank_fusion(
    dense_results: list,
    bm25_results: list,
    top_k: int = 5
) -> list:
    """Combine dense and BM25 rankings using RRF."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    scores = {}
    chunk_data = {}

    for results in [dense_results, bm25_results]:

        for rank, result in enumerate(results, start=1):

            chunk_id = get_chunk_id(result)

            rrf_score = 1 / (RRF_K + rank)

            scores[chunk_id] = (
                scores.get(chunk_id, 0) + rrf_score
            )

            if chunk_id not in chunk_data:

                chunk_data[chunk_id] = result.copy()

            else:

                existing = chunk_data[chunk_id]

                for key, value in result.items():

                    if value is None or value == "" or value == []:
                        continue

                    if (
                        existing.get(key) is None
                        or existing.get(key) == ""
                        or existing.get(key) == []
                    ):
                        existing[key] = value

    ranked_chunks = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    final_results = []

    for chunk_id, score in ranked_chunks[:top_k]:

        result = chunk_data[chunk_id].copy()
        result["rrf_score"] = score

        final_results.append(result)

    return final_results


def retrieve_for_paper(
    query: str,
    paper_id: str,
    chunks: list,
    bm25,
    candidate_k: int
) -> list:
    """Retrieve hybrid candidates for one specific paper."""

    dense_results = dense_search(
        query=query,
        top_k=candidate_k,
        paper_id=paper_id
    )

    keyword_results = bm25_search(
        query=query,
        chunks=chunks,
        bm25=bm25,
        top_k=candidate_k,
        paper_id=paper_id
    )

    return reciprocal_rank_fusion(
        dense_results=dense_results,
        bm25_results=keyword_results,
        top_k=candidate_k
    )


def hybrid_search(
    query: str,
    top_k: int = 5,
    candidate_k: int = 10,
    paper_id: str = None
) -> list:
    """
    Perform Dense + BM25 hybrid retrieval.

    Normal questions:
        Global Dense + BM25 + RRF retrieval.

    Comparison questions:
        Identify mentioned papers and retrieve separately
        from each paper before combining the candidates.

    If paper_id is provided:
        Retrieve only from that specific paper.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty")

    if top_k <= 0 or candidate_k <= 0:
        raise ValueError(
            "top_k and candidate_k must be positive"
        )

    if paper_id is not None and not paper_id.strip():
        raise ValueError("paper_id cannot be empty")

    print("\nRetrieving relevant research-paper chunks...")

    # Load the Qdrant chunks and create BM25 index.
    chunks = load_chunks()
    bm25 = build_bm25_index(chunks)

    # -------------------------------------------------
    # MODE 1: Explicit paper ID
    # -------------------------------------------------

    if paper_id is not None:

        print("\nPaper-specific retrieval enabled.")
        print("Paper ID:", paper_id)

        results = retrieve_for_paper(
            query=query,
            paper_id=paper_id,
            chunks=chunks,
            bm25=bm25,
            candidate_k=candidate_k
        )

        print(
            f"Paper-specific hybrid candidates: {len(results)}"
        )

        return results[:top_k] if top_k < len(results) else results

    # -------------------------------------------------
    # MODE 2: Comparison-aware retrieval
    # -------------------------------------------------

    if is_comparison_query(query):

        print("\nComparison query detected.")

        papers = discover_papers(chunks)

        selected_papers = identify_comparison_papers(
            query=query,
            papers=papers
        )

        if len(selected_papers) >= 2:

            print(
                f"Identified {len(selected_papers)} papers "
                "for comparison:"
            )

            combined_results = []

            for selected_id in selected_papers:

                title = papers[selected_id]["title"]

                print(f"\nRetrieving from: {title}")

                paper_results = retrieve_for_paper(
                    query=query,
                    paper_id=selected_id,
                    chunks=chunks,
                    bm25=bm25,
                    candidate_k=candidate_k
                )

                print(
                    f"Candidates retrieved: {len(paper_results)}"
                )

                combined_results.extend(paper_results)

            combined_results.sort(
                key=lambda item: item.get("rrf_score", 0),
                reverse=True
            )

            print(
                "\nTotal comparison candidates:",
                len(combined_results)
            )

            # Do not truncate to candidate_k here.
            # Preserve candidates from every identified paper
            # for the downstream Cohere reranker.
            return combined_results

        print(
            "\nCould not identify at least two papers "
            "from the comparison query."
        )

        print("Falling back to global hybrid retrieval.")

    # -------------------------------------------------
    # MODE 3: Normal global retrieval
    # -------------------------------------------------

    print("\nUsing global hybrid retrieval.")

    dense_results = dense_search(
        query=query,
        top_k=candidate_k,
        paper_id=None
    )

    print(
        f"Dense candidates retrieved: {len(dense_results)}"
    )

    keyword_results = bm25_search(
        query=query,
        chunks=chunks,
        bm25=bm25,
        top_k=candidate_k,
        paper_id=None
    )

    print(
        f"BM25 candidates retrieved: {len(keyword_results)}"
    )

    hybrid_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        bm25_results=keyword_results,
        top_k=top_k
    )

    print(
        f"Hybrid candidates retrieved: {len(hybrid_results)}"
    )

    return hybrid_results


if __name__ == "__main__":

    query = input("\nEnter your research question: ")

    selected_paper_id = input(
        "Enter paper ID (press Enter for automatic selection): "
    ).strip()

    try:

        results = hybrid_search(
            query=query,
            top_k=5,
            candidate_k=10,
            paper_id=selected_paper_id or None
        )

        print("\nHybrid Retrieval Results")
        print("=" * 70)

        for rank, result in enumerate(results, start=1):

            print(f"\nRank: {rank}")
            print(
                "RRF Score:",
                round(result["rrf_score"], 6)
            )
            print("Paper ID:", result.get("paper_id"))
            print("Title:", result.get("paper_title"))
            print("Page:", result.get("page_number"))
            print("Chunk:", result.get("chunk_index"))
            print("Text:", result.get("text", "")[:500])

            print("-" * 70)

    except Exception as error:

        print("\nHybrid Retrieval Error:", error)
