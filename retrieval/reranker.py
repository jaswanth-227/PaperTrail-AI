
import os
import re
from collections import Counter

import cohere
from dotenv import load_dotenv

from retrieval.hybrid_retriever import hybrid_search


# --------------------------------------------------
# Configuration
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("COHERE_API_KEY")

if not API_KEY:
    raise ValueError(
        "COHERE_API_KEY not found in .env file"
    )

client = cohere.ClientV2(api_key=API_KEY)

MODEL_NAME = "rerank-v5.0-fast"

DEFAULT_CANDIDATE_K = 30
DEFAULT_TOP_K = 6


# --------------------------------------------------
# 1. Prepare documents for reranking
# --------------------------------------------------

def prepare_documents(chunks: list) -> list:
    """
    Prepare research-paper chunks for Cohere reranking.

    Includes paper title, page number and chunk content.
    """

    documents = []

    for chunk in chunks:

        title = (
            chunk.get("paper_title")
            or chunk.get("title")
            or "Unknown Research Paper"
        )

        page = chunk.get("page_number", "Unknown")

        text = chunk.get("text", "")

        documents.append(
            f"Research Paper: {title}\n"
            f"Page: {page}\n"
            f"Content: {text}"
        )

    return documents


# --------------------------------------------------
# 2. Cohere Semantic Reranking
# --------------------------------------------------

def rerank_chunks(
    query: str,
    chunks: list,
    top_k: int = 5
) -> list:
    """
    Rerank hybrid retrieval candidates using Cohere.

    Preserves all original chunk metadata.
    """

    if not query or not query.strip():
        raise ValueError("Query cannot be empty")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if not chunks:
        return []

    documents = prepare_documents(chunks)

    response = client.rerank(
        model=MODEL_NAME,
        query=query,
        documents=documents,
        top_n=min(top_k, len(documents))
    )

    reranked_results = []

    for result in response.results:

        original_chunk = chunks[result.index].copy()

        original_chunk["rerank_score"] = (
            result.relevance_score
        )

        reranked_results.append(original_chunk)

    return reranked_results


# --------------------------------------------------
# 3. Detect Comparison Questions
# --------------------------------------------------

def is_comparison_query(query: str) -> bool:
    """
    Detect whether a question explicitly requests
    comparison between research papers or methods.
    """

    if not query or not query.strip():
        return False

    comparison_patterns = [
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bcontrast\b",
        r"\bdifference(s)?\b",
        r"\bsimilarit(y|ies)\b",
        r"\bversus\b",
        r"\bvs\.?\b",
        r"\bcompared with\b",
        r"\bcompared to\b",
        r"\bboth papers\b",
        r"\bacross papers\b",
        r"\bbetween .+ and .+\b"
    ]

    normalized_query = query.lower()

    return any(
        re.search(pattern, normalized_query)
        for pattern in comparison_patterns
    )


# --------------------------------------------------
# 4. Display Paper Distribution
# --------------------------------------------------

def display_paper_distribution(
    chunks: list,
    heading: str
) -> None:
    """
    Display how many retrieved chunks belong
    to each research paper.
    """

    print(f"\n{heading}")

    if not chunks:
        print("No candidates available.")
        return

    paper_counts = Counter()

    for chunk in chunks:

        title = (
            chunk.get("paper_title")
            or chunk.get("title")
            or "Unknown Research Paper"
        )

        paper_counts[title] += 1

    for title, count in paper_counts.items():

        print(f"{title}: {count} chunks")

    print("Total:", len(chunks))


# --------------------------------------------------
# 5. Balanced Multi-Paper Selection
# --------------------------------------------------

def select_balanced_chunks(
    reranked_chunks: list,
    top_k: int = 6
) -> list:
    """
    Select reranked chunks using round-robin
    paper-level diversity.

    Chunks within each paper retain their
    Cohere relevance ranking.
    """

    if not reranked_chunks or top_k <= 0:
        return []

    paper_groups = {}
    paper_order = []

    # Group candidates by paper.

    for chunk in reranked_chunks:

        paper_id = (
            chunk.get("paper_id")
            or chunk.get("doi")
            or chunk.get("paper_title")
            or chunk.get("title")
            or "unknown_paper"
        )

        paper_id = str(paper_id).strip().lower()

        if paper_id not in paper_groups:

            paper_groups[paper_id] = []
            paper_order.append(paper_id)

        paper_groups[paper_id].append(chunk)

    selected = []

    # Round-robin selection.

    round_index = 0

    while len(selected) < top_k:

        added_in_round = False

        for paper_id in paper_order:

            chunks = paper_groups[paper_id]

            if round_index < len(chunks):

                selected.append(
                    chunks[round_index]
                )

                added_in_round = True

                if len(selected) >= top_k:
                    break

        if not added_in_round:
            break

        round_index += 1

    # Restore global Cohere relevance ordering.

    selected.sort(
        key=lambda chunk: chunk.get(
            "rerank_score", 0
        ),
        reverse=True
    )

    return selected


# --------------------------------------------------
# 6. Hybrid Retrieval + Semantic Reranking
# --------------------------------------------------

def search_with_reranking(
    query: str,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    top_k: int = DEFAULT_TOP_K,
    paper_id: str = None
) -> list:
    """
    Complete retrieval and reranking pipeline.

    Steps:

        1. Hybrid retrieval.
        2. Inspect candidate paper distribution.
        3. Cohere semantic reranking.
        4. Optional paper-level filtering.
        5. Query-intent-based selection.

    Strategies:

        A. Explicit paper_id:
           Paper-specific retrieval.

        B. Comparison question:
           Balanced multi-paper selection.

        C. Normal research question:
           Highest relevance-scoring chunks.
    """

    if not query or not query.strip():
        raise ValueError("Query cannot be empty")

    if candidate_k <= 0 or top_k <= 0:
        raise ValueError(
            "candidate_k and top_k must be positive"
        )

    if paper_id is not None:

        paper_id = str(paper_id).strip()

        if not paper_id:
            paper_id = None

    # Step 1: Hybrid retrieval.

    print("\nRetrieving hybrid candidates...")

    candidates = hybrid_search(
        query=query,
        top_k=candidate_k,
        candidate_k=candidate_k,
        paper_id=paper_id
    )

    print(
        "\nHybrid candidates retrieved:",
        len(candidates)
    )

    if not candidates:
        return []

    # Step 2: Inspect candidate distribution.

    display_paper_distribution(
        chunks=candidates,
        heading="Candidate Paper Distribution (Before Reranking)"
    )

    # Step 3: Cohere semantic reranking.

    print("\nReranking all hybrid candidates...")

    reranked_results = rerank_chunks(
        query=query,
        chunks=candidates,
        top_k=len(candidates)
    )

    print(
        "Candidates reranked:",
        len(reranked_results)
    )

    if not reranked_results:
        return []

    # Step 4: Explicit paper-specific filtering.

    if paper_id is not None:

        results = [
            chunk
            for chunk in reranked_results
            if str(
                chunk.get("paper_id", "")
            ).strip() == paper_id
        ]

        results = results[:top_k]

        print("\nPaper-specific retrieval selected.")

        print(
            "Paper-specific results:",
            len(results)
        )

        return results

    # Step 5: Detect query intent.

    comparison_query = is_comparison_query(query)

    if comparison_query:

        print("\nComparison question detected.")

        results = select_balanced_chunks(
            reranked_chunks=reranked_results,
            top_k=top_k
        )

        selection_strategy = "BALANCED"

    else:

        print("\nStandard research question detected.")

        results = reranked_results[:top_k]

        selection_strategy = "RELEVANCE"

    print(
        "\nSelection Strategy:",
        selection_strategy
    )

    print(
        "Selected Results:",
        len(results)
    )

    # Step 6: Display final distribution.

    display_paper_distribution(
        chunks=results,
        heading="Selected Paper Distribution"
    )

    return results


# --------------------------------------------------
# 7. Main Execution
# --------------------------------------------------

if __name__ == "__main__":

    query = input(
        "\nEnter your research question: "
    )

    selected_paper_id = input(
        "Enter paper ID "
        "(press Enter for automatic selection): "
    ).strip()

    if not selected_paper_id:
        selected_paper_id = None

    try:

        results = search_with_reranking(
            query=query,
            candidate_k=DEFAULT_CANDIDATE_K,
            top_k=DEFAULT_TOP_K,
            paper_id=selected_paper_id
        )

        print("\nSemantic Reranking Results")
        print("=" * 70)

        for rank, result in enumerate(
            results,
            start=1
        ):

            print(f"\nRank: {rank}")

            print(
                "Rerank Score:",
                round(
                    result.get("rerank_score", 0),
                    4
                )
            )

            print(
                "RRF Score:",
                round(
                    result.get("rrf_score", 0),
                    6
                )
            )

            print("\nPaper Information")

            print("Paper ID:", result.get("paper_id"))

            print(
                "Title:",
                result.get("paper_title")
            )

            print("Authors:", result.get("authors"))
            print("Year:", result.get("year"))
            print("DOI:", result.get("doi"))

            print("\nChunk Information")

            print("Page:", result.get("page_number"))

            print(
                "Chunk Index:",
                result.get("chunk_index")
            )

            print("\nText Preview:")

            print(
                result.get("text", "")[:500]
            )

            print("-" * 70)

    except Exception as error:

        print("\nReranking Error:", error)
