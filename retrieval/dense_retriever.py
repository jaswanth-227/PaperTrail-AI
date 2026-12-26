
from vectorstore.database import (
    get_qdrant_client,
    COLLECTION_NAME
)

from embeddings.embedder import generate_query_embedding

from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue
)


def dense_search(
    query: str,
    top_k: int = 5,
    paper_id: str = None
) -> list:
    """
    Retrieve relevant chunks using dense vector search.

    Optionally restrict retrieval to a specific paper.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if paper_id is not None and not paper_id.strip():
        raise ValueError("paper_id cannot be empty")

    query_vector = generate_query_embedding(query)

    client = get_qdrant_client()

    try:
        query_filter = None

        if paper_id is not None:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="paper_id",
                        match=MatchValue(value=paper_id)
                    )
                ]
            )

        search_result = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True
        )

        results = []

        for point in search_result.points:

            payload = point.payload or {}

            title = (
                payload.get("title")
                or payload.get("paper_title")
                or "Unknown Paper"
            )

            results.append({
                "id": point.id,
                "score": point.score,

                "paper_id": payload.get("paper_id"),
                "title": title,
                "paper_title": title,
                "authors": payload.get("authors", []),
                "year": payload.get("year"),
                "doi": payload.get("doi"),
                "source": payload.get("source"),
                "pdf_url": payload.get("pdf_url"),

                "text": payload.get("text", ""),
                "page_number": payload.get("page_number"),
                "chunk_index": payload.get("chunk_index")
            })

        return results

    finally:
        client.close()


if __name__ == "__main__":

    query = input("\nEnter your research question: ")

    try:
        results = dense_search(
            query=query,
            top_k=5
        )

        for rank, result in enumerate(results, start=1):
            print(f"\nRank: {rank}")
            print("Paper:", result["paper_title"])
            print("Paper ID:", result["paper_id"])
            print("Score:", result["score"])
            print("Page:", result["page_number"])
            print("Chunk:", result["chunk_index"])
            print("Text:", result["text"][:300])

    except Exception as error:
        print("\nRetrieval Error:", error)
