
import re
import unicodedata


# --------------------------------------------------
# 1. Normalize paper titles
# --------------------------------------------------

def normalize_title(title: str) -> str:
    """
    Normalize titles for comparison.
    """

    if not title:
        return ""

    title = unicodedata.normalize("NFKC", str(title))
    title = title.casefold()

    title = re.sub(
        r"[\u2010-\u2015\u2212]",
        "-",
        title
    )

    title = re.sub(
        r"[^\w\s]",
        " ",
        title
    )

    title = re.sub(
        r"\s+",
        " ",
        title
    )

    return title.strip()


# --------------------------------------------------
# 2. Extract citations
# --------------------------------------------------

def extract_citations(answer: str) -> list:
    """
    Extract citations from complete bracket pairs.

    Accepted:
    [Paper Title, p. 2, Chunk 3]

    Rejected:
    [Citation: Paper Title, p. 2, Chunk 3]
    【Paper Title, p. 2, Chunk 3】
    [Paper A, p. 1, Chunk 2; Paper B, p. 2, Chunk 3]

    Only complete bracketed references are counted.
    This prevents duplicate detections from matching
    parts of paper titles outside citation brackets.
    """

    if not answer:
        return []

    citations = []

    ascii_pattern = re.compile(
        r"\[([^\[\]\n]+)\]"
    )

    unicode_pattern = re.compile(
        r"【([^【】\n]+)】"
    )

    details_pattern = re.compile(
        r"(.+?),\s*p\.?\s*(\d+),\s*Chunk\s*(\d+)",
        re.IGNORECASE
    )

    # --------------------------------------------------
    # Extract ASCII square-bracket citations
    # --------------------------------------------------

    for match in ascii_pattern.finditer(answer):

        citation_text = match.group(0)
        content = match.group(1).strip()

        # Incorrect Citation: prefix

        if re.match(
            r"^Citation\s*:",
            content,
            flags=re.IGNORECASE
        ):

            citations.append({
                "paper_title": "",
                "page_number": None,
                "chunk_index": None,
                "citation_text": citation_text,
                "format_valid": False,
                "format_error": (
                    "Remove the 'Citation:' prefix."
                )
            })

            continue

        # Multiple citations inside one bracket

        if ";" in content:

            citations.append({
                "paper_title": "",
                "page_number": None,
                "chunk_index": None,
                "citation_text": citation_text,
                "format_valid": False,
                "format_error": (
                    "Each citation must have "
                    "its own pair of brackets."
                )
            })

            continue

        detail_match = details_pattern.fullmatch(content)

        if not detail_match:

            citations.append({
                "paper_title": "",
                "page_number": None,
                "chunk_index": None,
                "citation_text": citation_text,
                "format_valid": False,
                "format_error": (
                    "Malformed citation. Expected "
                    "[Paper Title, p. X, Chunk Y]."
                )
            })

            continue

        citations.append({
            "paper_title": detail_match.group(1).strip(),
            "page_number": int(detail_match.group(2)),
            "chunk_index": int(detail_match.group(3)),
            "citation_text": citation_text,
            "format_valid": True,
            "format_error": None
        })

    # --------------------------------------------------
    # Extract Unicode citations as invalid
    # --------------------------------------------------

    for match in unicode_pattern.finditer(answer):

        citations.append({
            "paper_title": "",
            "page_number": None,
            "chunk_index": None,
            "citation_text": match.group(0),
            "format_valid": False,
            "format_error": (
                "Use ASCII square brackets instead "
                "of Unicode citation brackets."
            )
        })

    return citations


# --------------------------------------------------
# 3. Calculate citation coverage
# --------------------------------------------------

def calculate_citation_coverage(answer: str) -> dict:
    """
    Calculate the percentage of answer paragraphs
    containing at least one citation marker.

    Citation coverage is different from citation
    validity.

    Coverage checks citation presence.
    Validity checks whether references exist
    in the retrieved research-paper context.

    This is a structural heuristic, not a semantic
    assessment of whether the citation supports
    every claim in the paragraph.
    """

    if not answer or not answer.strip():

        return {
            "total_paragraphs": 0,
            "cited_paragraphs": 0,
            "uncited_paragraphs": [],
            "citation_coverage": 0.0
        }

    # Split answer using blank lines.

    raw_paragraphs = re.split(
        r"\n\s*\n",
        answer.strip()
    )

    paragraphs = []

    for paragraph in raw_paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        # Remove standalone Markdown heading markers.
        cleaned = re.sub(
            r"^#{1,6}\s*",
            "",
            paragraph
        ).strip()

        # Ignore standalone headings and labels.
        if (
            cleaned.startswith("**")
            and cleaned.endswith("**")
            and len(cleaned) < 150
        ):
            continue

        if not cleaned:
            continue

        paragraphs.append(cleaned)

    # Recognize ASCII and Unicode citation markers.
    citation_marker_pattern = re.compile(
        r"\[[^\[\]\n]+\]|【[^【】\n]+】"
    )

    cited_paragraphs = []
    uncited_paragraphs = []

    for paragraph in paragraphs:

        if citation_marker_pattern.search(paragraph):
            cited_paragraphs.append(paragraph)
        else:
            uncited_paragraphs.append(paragraph)

    total = len(paragraphs)
    cited = len(cited_paragraphs)

    coverage = (
        cited / total
    ) * 100 if total else 0.0

    return {
        "total_paragraphs": total,
        "cited_paragraphs": cited,
        "uncited_paragraphs": uncited_paragraphs,
        "citation_coverage": round(coverage, 2)
    }


# --------------------------------------------------
# 4. Validate citations
# --------------------------------------------------

def validate_citations(
    answer: str,
    retrieved_chunks: list
) -> dict:
    """
    Validate citations against retrieved chunks.

    Checks:
    - Citation formatting
    - Exact normalized paper title
    - Exact page number
    - Exact chunk index

    Also calculates citation coverage separately.
    """

    citations = extract_citations(answer)

    coverage_report = calculate_citation_coverage(answer)

    if not citations:

        return {
            "total_citations": 0,
            "valid_citations": 0,
            "invalid_citations": [],
            "citation_validity": 0.0,
            "status": "NO_CITATIONS",
            "message": "No citations found.",
            **coverage_report
        }

    available_references = set()

    for chunk in retrieved_chunks:

        title = (
            chunk.get("paper_title")
            or chunk.get("title")
            or ""
        )

        normalized_title = normalize_title(title)

        page = chunk.get("page_number")
        chunk_index = chunk.get("chunk_index")

        if (
            normalized_title
            and page is not None
            and chunk_index is not None
        ):

            available_references.add((
                normalized_title,
                int(page),
                int(chunk_index)
            ))

    valid_citations = []
    invalid_citations = []

    for citation in citations:

        if not citation["format_valid"]:

            invalid_citations.append({
                **citation,
                "reason": citation["format_error"]
            })

            continue

        reference = (
            normalize_title(citation["paper_title"]),
            citation["page_number"],
            citation["chunk_index"]
        )

        if reference in available_references:

            valid_citations.append(citation)

        else:

            invalid_citations.append({
                **citation,
                "reason": (
                    "Exact paper title, page number, "
                    "or chunk index was not found "
                    "in the retrieved context."
                )
            })

    total = len(citations)
    valid_count = len(valid_citations)

    validity = (
        valid_count / total
    ) * 100 if total else 0.0

    status = (
        "ALL_VALID"
        if valid_count == total
        else "INVALID_CITATIONS_FOUND"
    )

    return {
        "total_citations": total,
        "valid_citations": valid_count,
        "invalid_citations": invalid_citations,
        "citation_validity": round(validity, 2),
        "status": status,
        "message": (
            f"{valid_count} out of {total} citations "
            "match the retrieved context."
        ),
        **coverage_report
    }


# --------------------------------------------------
# 5. Standalone Testing
# --------------------------------------------------

if __name__ == "__main__":

    sample_title = (
        "Fully Convolutional Network for "
        "Automatic Road Extraction from Satellite Imagery"
    )

    sample_chunks = [
        {
            "paper_title": sample_title,
            "page_number": 1,
            "chunk_index": 4
        },
        {
            "paper_title": sample_title,
            "page_number": 2,
            "chunk_index": 3
        }
    ]

    sample_answer = f"""
The encoder extracts image features.
[{sample_title}, p. 1, Chunk 4]

The decoder reconstructs spatial information.
[{sample_title}, p. 2, Chunk 3]

This paragraph contains an unsupported citation.
[{sample_title}, p. 2, Chunk 99]

This paragraph uses Unicode brackets.
【{sample_title}, p. 1, Chunk 4】

This paragraph combines citations.
[{sample_title}, p. 1, Chunk 4; p. 2, Chunk 3]

This factual paragraph has no citation.
"""

    report = validate_citations(
        answer=sample_answer,
        retrieved_chunks=sample_chunks
    )

    print("\nCITATION VALIDATION REPORT")
    print("=" * 60)

    print("Total citations:", report["total_citations"])
    print("Valid citations:", report["valid_citations"])

    print(
        "Citation validity:",
        str(report["citation_validity"]) + "%"
    )

    print("Status:", report["status"])

    print("\nCITATION COVERAGE")

    print("Total paragraphs:", report["total_paragraphs"])
    print("Cited paragraphs:", report["cited_paragraphs"])

    print(
        "Citation coverage:",
        str(report["citation_coverage"]) + "%"
    )

    if report["invalid_citations"]:

        print("\nINVALID CITATIONS")

        for citation in report["invalid_citations"]:

            print("\n", citation["citation_text"])
            print("Reason:", citation["reason"])

    if report["uncited_paragraphs"]:

        print("\nUNCITED PARAGRAPHS")

        for paragraph in report["uncited_paragraphs"]:

            print("-", paragraph)
