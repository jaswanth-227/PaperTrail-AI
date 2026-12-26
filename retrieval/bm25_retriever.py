
import re

from pathlib import Path
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VECTOR_DB_PATH = PROJECT_ROOT / "data" / "vectorstore"

COLLECTION_NAME = "research_papers"

SCROLL_BATCH_SIZE = 256


# --------------------------------------------------
# 1. Tokenization
# --------------------------------------------------

def tokenize(text: str) -> list:
    """
    Convert text into lowercase tokens.

    Supports alphanumeric terms and technical
    terms containing hyphens or underscores.
    """

    return re.findall(
        r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*",
        text.lower()
    )


# --------------------------------------------------
# 2. Load all chunks from Qdrant
# --------------------------------------------------

def load_chunks_from_qdrant() -> list:
    """
    Load all research-paper chunks from Qdrant.

    Retrieves payload metadata and text without
    downloading vectors.
    """

    if not VECTOR_DB_PATH.exists():
        raise FileNotFoundError(
            f"Qdrant database not found: {VECTOR_DB_PATH}"
        )

    client = None
    chunks = []

    try:

        client = QdrantClient(
            path=str(VECTOR_DB_PATH)
        )

        if not client.collection_exists(COLLECTION_NAME):
            raise ValueError(
                f"Collection '{COLLECTION_NAME}' does not exist."
            )

        collection_info = client.get_collection(
            COLLECTION_NAME
        )

        print(
            "Qdrant collection points:",
            collection_info.points_count
        )

        offset = None

        while True:

            records, next_offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=SCROLL_BATCH_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            for record in records:

                payload = record.payload or {}

                text = payload.get("text", "")

                if not text or not text.strip():
                    continue

                paper_title = (
                    payload.get("paper_title")
                    or payload.get("title")
                    or "Research Paper"
                )

                chunk = {
                    "id": str(record.id),

                    "paper_id": payload.get("paper_id"),

                    "title": paper_title,
                    "paper_title": paper_title,

                    "authors": payload.get("authors", []),
                    "year": payload.get("year"),
                    "doi": payload.get("doi"),
                    "source": payload.get("source"),
                    "pdf_url": payload.get("pdf_url"),

                    "text": text,

                    "page_number": payload.get("page_number"),
                    "chunk_index": payload.get("chunk_index")
                }

                chunks.append(chunk)

            if next_offset is None:
                break

            offset = next_offset

        print(
            f"Successfully loaded {len(chunks)} chunks from Qdrant."
        )

        return chunks

    finally:

        if client is not None:
            client.close()

# --------------------------------------------------
# Backward compatibility
# --------------------------------------------------

def load_chunks() -> list:
    """
    Backward-compatible loader used by hybrid retrieval.

    Loads all research-paper chunks from Qdrant.
    """

    return load_chunks_from_qdrant()
# --------------------------------------------------
# 3. Build BM25 index
# --------------------------------------------------

def build_bm25_index(chunks: list):
    """
    Build BM25 index from all available paper chunks.
    """

    if not chunks:
        raise ValueError(
            "No chunks available for BM25 indexing."
        )

    tokenized_corpus = [
        tokenize(chunk.get("text", ""))
        for chunk in chunks
    ]

    if not any(tokenized_corpus):
        raise ValueError(
            "No valid tokens found in the research-paper corpus."
        )

    bm25 = BM25Okapi(tokenized_corpus)

    print("BM25 index created successfully!")

    return bm25


# --------------------------------------------------
# 4. BM25 search
# --------------------------------------------------

def bm25_search(
    query: str,
    chunks: list,
    bm25,
    top_k: int = 5,
    paper_id: str = None
) -> list:
    """
    Retrieve research-paper chunks using BM25.

    Supports optional paper-specific filtering.
    """

    if not query or not query.strip():
        raise ValueError(
            "Search query cannot be empty."
        )

    if top_k <= 0:
        raise ValueError(
            "top_k must be positive."
        )

    if paper_id is not None and not paper_id.strip():
        raise ValueError(
            "paper_id cannot be empty."
        )

    if not chunks:
        return []

    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    # ----------------------------------------------
    # Restrict candidates to the selected paper
    # ----------------------------------------------

    candidate_indices = [
        index
        for index, chunk in enumerate(chunks)
        if (
            paper_id is None
            or str(chunk.get("paper_id")) == str(paper_id)
        )
    ]

    if not candidate_indices:
        print(
            f"No BM25 chunks found for paper ID: {paper_id}"
        )
        return []

    # ----------------------------------------------
    # Rank candidates
    # ----------------------------------------------

    ranked_indices = sorted(
        candidate_indices,
        key=lambda index: scores[index],
        reverse=True
    )

    results = []

    for index in ranked_indices[:top_k]:

        chunk = chunks[index]

        title = (
            chunk.get("paper_title")
            or chunk.get("title")
            or "Research Paper"
        )

        results.append({

            "score": float(scores[index]),

            "retrieval_type": "BM25",

            "paper_id": chunk.get("paper_id"),

            "title": title,
            "paper_title": title,

            "authors": chunk.get("authors", []),
            "year": chunk.get("year"),
            "doi": chunk.get("doi"),
            "source": chunk.get("source"),
            "pdf_url": chunk.get("pdf_url"),

            "text": chunk.get("text", ""),

            "page_number": chunk.get("page_number"),
            "chunk_index": chunk.get("chunk_index")

        })

    return results


# --------------------------------------------------
# 5. Standalone testing
# --------------------------------------------------

if __name__ == "__main__":

    try:

        print("=" * 65)
        print("PAPERTRAIL AI - BM25 RETRIEVAL TEST")
        print("=" * 65)

        # Load complete corpus from Qdrant
        chunks = load_chunks_from_qdrant()

        print("\nTotal chunks loaded:", len(chunks))

        # Display paper distribution
        paper_distribution = {}

        for chunk in chunks:

            paper = chunk.get("paper_title", "Unknown")

            paper_distribution[paper] = (
                paper_distribution.get(paper, 0) + 1
            )

        print("\nPAPER DISTRIBUTION")

        for paper, count in paper_distribution.items():

            print(f"{paper}: {count} chunks")

        # Build BM25 index
        bm25 = build_bm25_index(chunks)

        # Test CoANet-specific retrieval
        query = (
            "What is the role of the connectivity attention "
            "module in road extraction?"
        )

        target_paper_id = "0890a236fbd51675"

        print("\nQUERY:")
        print(query)

        print("\nPAPER-SPECIFIC BM25 SEARCH")

        results = bm25_search(
            query=query,
            chunks=chunks,
            bm25=bm25,
            top_k=5,
            paper_id=target_paper_id
        )

        print("\nBM25 RESULTS:", len(results))

        for rank, result in enumerate(results, start=1):

            print("\n" + "-" * 50)

            print("Rank:", rank)
            print("Paper:", result["paper_title"])
            print("Paper ID:", result["paper_id"])
            print("Score:", result["score"])
            print("Page:", result["page_number"])
            print("Chunk:", result["chunk_index"])
            print("Text:", result["text"][:300])

        # Final validation
        print("\n" + "=" * 65)
        print("BM25 TEST SUMMARY")
        print("=" * 65)

        print("Total Corpus Chunks:", len(chunks))
        print("BM25 Results:", len(results))

        print(
            "CoANet Retrieval:",
            "PASSED" if results else "FAILED"
        )

        print("=" * 65)

    except Exception as error:

        print("\nBM25 Retrieval Error:", error)
