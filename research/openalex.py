import requests
from typing import Optional

BASE_URL = "https://api.openalex.org/works"


def reconstruct_abstract(inverted_index: Optional[dict]) -> str:
    """
    Convert OpenAlex inverted-index abstract
    into normal readable text.
    """

    if not inverted_index:
        return "Abstract not available."

    word_positions = []

    for word, positions in inverted_index.items():
        for position in positions:
            word_positions.append((position, word))

    word_positions.sort(key=lambda item: item[0])

    abstract = " ".join(
        word for _, word in word_positions
    )

    return abstract


def search_openalex(query: str, limit: int = 10) -> list:
    """
    Search academic papers using OpenAlex API.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    limit = min(max(limit, 1), 100)

    params = {
        "search": query,
        "per_page": limit,
        "select": (
            "id,doi,title,publication_year,"
            "authorships,cited_by_count,"
            "primary_location,open_access,"
            "abstract_inverted_index,type"
        )
    }

    try:
        response = requests.get(
            BASE_URL,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        papers = []

        for item in data.get("results", []):

            authors = [
                authorship.get("author", {}).get(
                    "display_name", "Unknown"
                )
                for authorship in item.get("authorships", [])
            ]

            abstract = reconstruct_abstract(
                item.get("abstract_inverted_index")
            )

            primary_location = (
                item.get("primary_location") or {}
            )

            source_info = (
                primary_location.get("source") or {}
            )

            open_access = item.get("open_access") or {}

            paper = {
                "id": item.get("id"),
                "title": item.get("title") or "Untitled",
                "authors": authors,
                "year": item.get("publication_year"),
                "doi": item.get("doi"),
                "citations": item.get("cited_by_count", 0),
                "abstract": abstract,
                "journal": source_info.get("display_name"),
                "is_open_access": open_access.get(
                    "is_oa", False
                ),
                "pdf_url": open_access.get("oa_url"),
                "type": item.get("type"),
                "source": "OpenAlex"
            }

            papers.append(paper)

        return papers

    except requests.exceptions.RequestException as error:
        raise RuntimeError(f"OpenAlex API error: {error}") from error

    except ValueError as error:
        raise RuntimeError(f"OpenAlex response error: {error}") from error


if __name__ == "__main__":

    research_topic = (
        "Deep learning based road extraction "
        "from satellite imagery"
    )

    results = search_openalex(
        research_topic,
        limit=10
    )

    print(f"\nSearch Topic: {research_topic}")
    print(f"Total papers retrieved: {len(results)}")

    for index, paper in enumerate(results, start=1):

        print("\n" + "=" * 70)
        print(f"PAPER {index}")
        print("=" * 70)

        print("Title:", paper["title"])
        print("Authors:", ", ".join(paper["authors"]))
        print("Year:", paper["year"])
        print("Citations:", paper["citations"])
        print("Journal:", paper["journal"])
        print("DOI:", paper["doi"])
        print("Open Access:", paper["is_open_access"])
        print("PDF:", paper["pdf_url"])
        print("Source:", paper["source"])

        print("\nAbstract:")
        print(paper["abstract"][:700])
