import arxiv


def search_arxiv(query: str, limit: int = 10) -> list:
    """
    Search research papers using the arXiv API.
    """

    client = arxiv.Client(
        page_size=limit,
        delay_seconds=3,
        num_retries=3
    )

    search = arxiv.Search(
        query=query,
        max_results=limit,
        sort_by=arxiv.SortCriterion.Relevance
    )

    papers = []

    try:
        for result in client.results(search):

            paper = {
                "id": result.entry_id,
                "title": result.title,
                "authors": [
                    author.name for author in result.authors
                ],
                "year": result.published.year,
                "abstract": result.summary,
                "doi": result.doi,
                "journal": result.journal_ref,
                "pdf_url": result.pdf_url,
                "categories": result.categories,
                "source": "arXiv"
            }

            papers.append(paper)

    except Exception as error:
        raise RuntimeError(f"arXiv API error: {error}") from error

    return papers


if __name__ == "__main__":

    research_topic = (
    'all:"road extraction" AND '
    '(all:satellite OR all:"remote sensing")'
)

    results = search_arxiv(research_topic, limit=10)

    print(f"\nSearch Topic: {research_topic}")
    print(f"Total papers retrieved: {len(results)}")

    for index, paper in enumerate(results, start=1):

        print("\n" + "=" * 70)
        print(f"PAPER {index}")
        print("=" * 70)

        print("Title:", paper["title"])
        print("Authors:", ", ".join(paper["authors"]))
        print("Year:", paper["year"])
        print("arXiv ID:", paper["id"])
        print("DOI:", paper["doi"])
        print("PDF:", paper["pdf_url"])

        print("\nAbstract:")
        print(paper["abstract"][:700])
