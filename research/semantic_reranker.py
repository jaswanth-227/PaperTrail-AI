
import os
import cohere
from dotenv import load_dotenv

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

COHERE_API_KEY = os.getenv("COHERE_API_KEY")

RERANK_MODEL = "rerank-v5.0-fast"

if not COHERE_API_KEY:
    raise ValueError(
        "COHERE_API_KEY not found. Check your .env file."
    )

client = cohere.ClientV2(api_key=COHERE_API_KEY)


# --------------------------------------------------
# DOCUMENT PREPARATION
# --------------------------------------------------

def prepare_documents(papers: list) -> list:
    """
    Convert research paper metadata into documents
    suitable for Cohere reranking.
    """

    documents = []

    for paper in papers:

        title = paper.get("title") or "Untitled"

        abstract = paper.get("abstract") or ""

        document = (
            f"Title: {title}\n"
            f"Abstract: {abstract}"
        )

        documents.append(document)

    return documents


# --------------------------------------------------
# SEMANTIC RERANKING
# --------------------------------------------------

def rerank_papers(
    query: str,
    papers: list,
    top_k: int = 10
) -> list:
    """
    Rerank research papers according to semantic relevance.

    Input:
        query: User's research query.
        papers: List of standardized paper dictionaries.
        top_k: Number of final papers to return.

    Output:
        Semantically reranked paper dictionaries.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not papers:
        return []

    top_k = max(1, min(top_k, len(papers)))

    documents = prepare_documents(papers)

    try:

        response = client.rerank(
            model=RERANK_MODEL,
            query=query,
            documents=documents,
            top_n=top_k
        )

        reranked_papers = []

        for result in response.results:

            paper = papers[result.index].copy()

            paper["semantic_score"] = round(
                float(result.relevance_score),
                4
            )

            reranked_papers.append(paper)

        return reranked_papers

    except Exception as error:

        print(f"Cohere reranking error: {error}")

        return []


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    sample_query = (
        "Deep learning based road extraction "
        "from satellite imagery"
    )

    sample_papers = [
        {
            "title": "Road Extraction Using U-Net",
            "abstract": (
                "This paper proposes a U-Net architecture "
                "for extracting road networks from satellite images."
            )
        },
        {
            "title": "Deep Learning for Medical Image Segmentation",
            "abstract": (
                "This study investigates deep learning "
                "for medical image segmentation."
            )
        },
        {
            "title": "Satellite Image Road Segmentation Using Transformers",
            "abstract": (
                "This research explores transformer-based "
                "segmentation models for road extraction "
                "from high-resolution satellite imagery."
            )
        },
        {
            "title": "Natural Language Processing with BERT",
            "abstract": (
                "This paper studies contextual language "
                "representations using transformer models."
            )
        }
    ]

    results = rerank_papers(
        query=sample_query,
        papers=sample_papers,
        top_k=3
    )

    print("\n" + "=" * 70)
    print("COHERE SEMANTIC RERANKING RESULTS")
    print("=" * 70)

    for index, paper in enumerate(results, start=1):

        print("\n" + "-" * 70)
        print(f"RANK {index}")
        print("-" * 70)

        print("Title:", paper["title"])
        print("Semantic Score:", paper["semantic_score"])

        print("\nAbstract:")
        print(paper["abstract"])
