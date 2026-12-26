
import re
from typing import Optional

from research.openalex import search_openalex
from research.semantic_scholar import search_semantic_scholar
from research.arxiv_search import search_arxiv
from research.semantic_reranker import rerank_papers


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

STOP_WORDS = {
    "a", "an", "the", "is", "are", "of", "in", "on",
    "for", "to", "from", "and", "or", "with", "by",
    "based", "using", "via", "into", "this", "that",
    "which", "what", "how", "about", "study", "their",
    "these", "those", "its", "our", "we", "they",
    "can", "could", "will", "would", "has", "have",
    "had", "been", "being", "was", "were"
}

DEFAULT_MIN_RELEVANCE_SCORE = 45.0

TITLE_WEIGHT = 0.65
ABSTRACT_WEIGHT = 0.35

KEYWORD_WEIGHT = 0.85
PHRASE_WEIGHT = 0.15

DEFAULT_SEMANTIC_TOP_K = 10


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

def normalize_doi(doi: Optional[str]) -> Optional[str]:
    """Normalize DOI for duplicate detection."""

    if not doi:
        return None

    doi = doi.strip().lower()

    doi = re.sub(
        r"^https?://(dx\.)?doi\.org/",
        "",
        doi
    )

    doi = doi.rstrip(".,; ")

    return doi or None


def normalize_title(title: Optional[str]) -> str:
    """Normalize title for duplicate detection."""

    if not title:
        return ""

    title = title.lower()
    title = re.sub(r"[^a-z0-9\s]", "", title)
    title = re.sub(r"\s+", " ", title).strip()

    return title


# --------------------------------------------------
# STANDARDIZE PAPER METADATA
# --------------------------------------------------

def standardize_paper(paper: dict) -> dict:
    """Ensure all sources follow the same metadata structure."""

    source = paper.get("source", "Unknown")

    return {
        "id": paper.get("id"),
        "title": paper.get("title") or "Untitled",
        "authors": paper.get("authors") or [],
        "year": paper.get("year"),
        "doi": paper.get("doi"),
        "citations": paper.get("citations") or 0,
        "abstract": paper.get("abstract") or "",
        "journal": paper.get("journal"),
        "is_open_access": paper.get("is_open_access", False),
        "pdf_url": paper.get("pdf_url"),
        "categories": paper.get("categories") or [],
        "type": paper.get("type"),
        "source": source,
        "sources": [source]
    }


# --------------------------------------------------
# DUPLICATE DETECTION HELPERS
# --------------------------------------------------

def get_paper_key(paper: dict) -> str:
    """Generate a DOI-based or title-based paper key."""

    doi = normalize_doi(paper.get("doi"))

    if doi:
        return f"doi:{doi}"

    title = normalize_title(paper.get("title"))
    year = paper.get("year")

    if title:
        return f"title:{title}:{year or 'unknown'}"

    paper_id = paper.get("id")

    return f"id:{paper_id}" if paper_id else ""


# --------------------------------------------------
# MERGE PAPER METADATA
# --------------------------------------------------

def merge_paper(existing: dict, new: dict) -> dict:
    """Merge metadata from duplicate records."""

    for field in [
        "abstract",
        "journal",
        "pdf_url",
        "doi",
        "id",
        "year",
        "type"
    ]:

        if not existing.get(field) and new.get(field):
            existing[field] = new[field]

    # Prefer more complete author information.
    if len(new.get("authors", [])) > len(existing.get("authors", [])):
        existing["authors"] = new["authors"]

    # Keep maximum citation count.
    existing["citations"] = max(
        existing.get("citations", 0),
        new.get("citations", 0)
    )

    # Preserve open-access availability.
    existing["is_open_access"] = (
        existing.get("is_open_access", False)
        or new.get("is_open_access", False)
    )

    # Merge categories without duplicates.
    existing["categories"] = list(
        dict.fromkeys(
            existing.get("categories", [])
            + new.get("categories", [])
        )
    )

    # Merge source information.
    for source in new.get("sources", []):

        if source not in existing["sources"]:
            existing["sources"].append(source)

    return existing


# --------------------------------------------------
# CROSS-SOURCE DEDUPLICATION
# --------------------------------------------------

def remove_duplicates(papers: list) -> list:
    """
    Remove duplicate papers using:

    1. DOI matching.
    2. Normalized title + publication year matching.

    Records with conflicting DOIs are kept separate.
    """

    unique_papers = []

    doi_index = {}
    title_year_index = {}

    for raw_paper in papers:

        paper = standardize_paper(raw_paper)

        doi = normalize_doi(paper.get("doi"))
        title = normalize_title(paper.get("title"))
        year = paper.get("year")

        doi_key = f"doi:{doi}" if doi else None

        title_year_key = (
            f"title:{title}:{year}"
            if title and year is not None
            else None
        )

        matched_index = None

        # 1. DOI matching.
        if doi_key and doi_key in doi_index:
            matched_index = doi_index[doi_key]

        # 2. Title + year matching.
        if matched_index is None and title_year_key:

            candidate_indices = title_year_index.get(
                title_year_key,
                []
            )

            for candidate_index in candidate_indices:

                existing_doi = normalize_doi(
                    unique_papers[candidate_index].get("doi")
                )

                # Merge only when DOI information is compatible.
                if (
                    not existing_doi
                    or not doi
                    or existing_doi == doi
                ):

                    matched_index = candidate_index
                    break

        # 3. Merge or add new paper.
        if matched_index is not None:

            existing = unique_papers[matched_index]

            unique_papers[matched_index] = merge_paper(
                existing,
                paper
            )

            if doi_key:
                doi_index[doi_key] = matched_index

        else:

            new_index = len(unique_papers)

            unique_papers.append(paper)

            if doi_key:
                doi_index[doi_key] = new_index

            if title_year_key:

                title_year_index.setdefault(
                    title_year_key,
                    []
                ).append(new_index)

    return unique_papers


# --------------------------------------------------
# KEYWORD EXTRACTION
# --------------------------------------------------

def extract_keywords(text: str) -> set:
    """Extract meaningful keywords from text."""

    words = re.findall(
        r"[a-zA-Z0-9]+",
        text.lower()
    )

    return {
        word for word in words
        if word not in STOP_WORDS and len(word) > 1
    }


# --------------------------------------------------
# PHRASE EXTRACTION
# --------------------------------------------------

def extract_phrases(
    text: str,
    min_n: int = 2,
    max_n: int = 3
) -> set:
    """Extract meaningful consecutive word phrases."""

    words = re.findall(
        r"[a-zA-Z0-9]+",
        text.lower()
    )

    phrases = set()

    for n in range(min_n, max_n + 1):

        for i in range(len(words) - n + 1):

            phrase_words = words[i:i + n]

            if any(word in STOP_WORDS for word in phrase_words):
                continue

            phrases.add(" ".join(phrase_words))

    return phrases


# --------------------------------------------------
# KEYWORD-BASED RELEVANCE SCORING
# --------------------------------------------------

def calculate_relevance(
    paper: dict,
    query: str
) -> float:
    """
    Calculate keyword-based relevance.

    Title weight: 65%
    Abstract weight: 35%

    Keyword contribution: 85%
    Phrase contribution: 15%

    Returns a heuristic score between 0 and 100.
    """

    query_keywords = extract_keywords(query)

    if not query_keywords:
        return 0.0

    title_keywords = extract_keywords(
        paper.get("title", "")
    )

    abstract_keywords = extract_keywords(
        paper.get("abstract", "")
    )

    # Keyword coverage.
    title_matches = query_keywords & title_keywords
    abstract_matches = query_keywords & abstract_keywords

    title_coverage = (
        len(title_matches) / len(query_keywords)
    )

    abstract_coverage = (
        len(abstract_matches) / len(query_keywords)
    )

    keyword_score = (
        TITLE_WEIGHT * title_coverage
        + ABSTRACT_WEIGHT * abstract_coverage
    )

    # Phrase matching.
    query_phrases = extract_phrases(query)

    title_phrases = extract_phrases(
        paper.get("title", "")
    )

    abstract_phrases = extract_phrases(
        paper.get("abstract", "")
    )

    if query_phrases:

        title_phrase_matches = (
            query_phrases & title_phrases
        )

        abstract_phrase_matches = (
            query_phrases & abstract_phrases
        )

        title_phrase_coverage = (
            len(title_phrase_matches) / len(query_phrases)
        )

        abstract_phrase_coverage = (
            len(abstract_phrase_matches) / len(query_phrases)
        )

        phrase_score = (
            TITLE_WEIGHT * title_phrase_coverage
            + ABSTRACT_WEIGHT * abstract_phrase_coverage
        )

    else:
        phrase_score = 0.0

    # Final score.
    final_score = (
        KEYWORD_WEIGHT * keyword_score
        + PHRASE_WEIGHT * phrase_score
    )

    return round(final_score * 100, 2)


# --------------------------------------------------
# RELEVANCE FILTERING
# --------------------------------------------------

def filter_relevant_papers(
    papers: list,
    query: str,
    min_score: float = DEFAULT_MIN_RELEVANCE_SCORE
) -> list:
    """Filter papers using minimum keyword relevance."""

    relevant_papers = []

    for paper in papers:

        score = calculate_relevance(
            paper,
            query
        )

        paper["relevance_score"] = score

        if score >= min_score:
            relevant_papers.append(paper)

    return relevant_papers


# --------------------------------------------------
# KEYWORD RANKING
# --------------------------------------------------

def rank_papers(papers: list, query: str) -> list:
    """Rank papers using keyword relevance."""

    for paper in papers:

        paper["relevance_score"] = calculate_relevance(
            paper,
            query
        )

    return sorted(
        papers,
        key=lambda paper: paper["relevance_score"],
        reverse=True
    )


# --------------------------------------------------
# SEMANTIC RERANKING
# --------------------------------------------------

def apply_semantic_reranking(
    query: str,
    papers: list,
    top_k: int = DEFAULT_SEMANTIC_TOP_K
) -> list:
    """
    Apply Cohere semantic reranking to keyword-filtered papers.

    If Cohere fails, preserve the keyword-ranked results.
    """

    if not papers:
        return []

    print("\n" + "-" * 70)
    print("Applying Cohere semantic reranking...")
    print("-" * 70)

    try:

        semantic_results = rerank_papers(
            query=query,
            papers=papers,
            top_k=top_k
        )

        # The reranker returns an empty list on failure.
        # Preserve the keyword-ranked papers in that case.
        if not semantic_results:

            print(
                "Semantic reranking unavailable. "
                "Using keyword-based ranking as fallback."
            )

            return papers[:top_k]

        print(
            f"Cohere reranking completed: "
            f"{len(semantic_results)} papers returned."
        )

        return semantic_results

    except Exception as error:

        print(f"Semantic reranking failed: {error}")

        print(
            "Using keyword-based ranking as fallback."
        )

        return papers[:top_k]


# --------------------------------------------------
# UNIFIED SEARCH
# --------------------------------------------------

def search_all_sources(
    query: str,
    limit_per_source: int = 10,
    source_queries: Optional[dict] = None,
    min_score: float = DEFAULT_MIN_RELEVANCE_SCORE,
    semantic_top_k: int = DEFAULT_SEMANTIC_TOP_K,
    use_semantic_reranking: bool = True
) -> list:
    """
    Unified research paper discovery pipeline.

    1. Search OpenAlex.
    2. Search Semantic Scholar.
    3. Search arXiv.
    4. Standardize metadata.
    5. Remove duplicates.
    6. Calculate keyword relevance.
    7. Filter irrelevant papers.
    8. Rank using keyword relevance.
    9. Apply Cohere semantic reranking.
    10. Return final ranked papers.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    limit_per_source = min(
        max(limit_per_source, 1),
        100
    )

    if not 0 <= min_score <= 100:
        raise ValueError("min_score must be between 0 and 100.")

    if semantic_top_k < 1:
        raise ValueError("semantic_top_k must be at least 1.")

    if source_queries is None:
        source_queries = {}

    all_papers = []

    sources = [
        ("OpenAlex", search_openalex),
        ("Semantic Scholar", search_semantic_scholar),
        ("arXiv", search_arxiv)
    ]

    # ----------------------------------------------
    # 1. SEARCH ALL SOURCES
    # ----------------------------------------------

    for source_name, search_function in sources:

        current_query = source_queries.get(
            source_name,
            query
        )

        print("\n" + "-" * 70)
        print(f"Searching {source_name}...")
        print("Query:", current_query)

        try:

            results = search_function(
                current_query,
                limit=limit_per_source
            )

            print(
                f"{source_name}: {len(results)} papers retrieved."
            )

            all_papers.extend(results)

        except Exception as error:

            print(
                f"{source_name} search failed: {error}"
            )

    # ----------------------------------------------
    # 2. REMOVE DUPLICATES
    # ----------------------------------------------

    unique_papers = remove_duplicates(all_papers)

    # ----------------------------------------------
    # 3. KEYWORD RELEVANCE FILTERING
    # ----------------------------------------------

    relevant_papers = filter_relevant_papers(
        unique_papers,
        query,
        min_score=min_score
    )

    # ----------------------------------------------
    # 4. KEYWORD RANKING
    # ----------------------------------------------

    keyword_ranked_papers = rank_papers(
        relevant_papers,
        query
    )

    # ----------------------------------------------
    # 5. SEMANTIC RERANKING
    # ----------------------------------------------

    if use_semantic_reranking:

        final_papers = apply_semantic_reranking(
            query=query,
            papers=keyword_ranked_papers,
            top_k=semantic_top_k
        )

    else:

        final_papers = keyword_ranked_papers[:semantic_top_k]

    # ----------------------------------------------
    # 6. SEARCH SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 70)
    print("UNIFIED SEARCH SUMMARY")
    print("=" * 70)

    print("Total retrieved:", len(all_papers))

    print("Unique papers:", len(unique_papers))

    print(
        "Duplicates removed:",
        len(all_papers) - len(unique_papers)
    )

    print("Keyword-relevant papers:", len(relevant_papers))

    print(
        "Filtered out:",
        len(unique_papers) - len(relevant_papers)
    )

    print("Minimum relevance threshold:", min_score)

    print("Semantic reranking enabled:", use_semantic_reranking)

    print("Final papers returned:", len(final_papers))

    return final_papers


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    research_topic = (
        "Deep learning based road extraction "
        "from satellite imagery"
    )

    source_queries = {

        "OpenAlex": research_topic,

        "Semantic Scholar": research_topic,

        "arXiv": (
            'all:"road extraction" AND '
            '(all:satellite OR all:"remote sensing")'
        )
    }

    results = search_all_sources(
        query=research_topic,
        limit_per_source=10,
        source_queries=source_queries,
        min_score=DEFAULT_MIN_RELEVANCE_SCORE,
        semantic_top_k=10,
        use_semantic_reranking=True
    )

    # ----------------------------------------------
    # DISPLAY FINAL RESULTS
    # ----------------------------------------------

    for index, paper in enumerate(results, start=1):

        print("\n" + "=" * 70)
        print(f"FINAL PAPER RANK {index}")
        print("=" * 70)

        print("Title:", paper["title"])

        print(
            "Keyword Relevance:",
            paper.get("relevance_score", "N/A"),
            "%"
        )

        print(
            "Semantic Score:",
            paper.get("semantic_score", "N/A")
        )

        print("Authors:", ", ".join(paper["authors"]))
        print("Year:", paper["year"])
        print("Citations:", paper["citations"])
        print("Journal:", paper["journal"])
        print("DOI:", paper["doi"])
        print("Open Access:", paper["is_open_access"])
        print("PDF:", paper["pdf_url"])
        print("Sources:", ", ".join(paper["sources"]))

        print("\nAbstract:")

        print(
            paper["abstract"][:500]
            if paper["abstract"]
            else "Abstract not available."
        )
