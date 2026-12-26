
from typing import List, Dict
from pathlib import Path
import hashlib
import re


def generate_paper_id(paper_metadata: Dict) -> str:
    """
    Generate a stable ID using DOI, paper ID, or title.
    """

    identity = (
        paper_metadata.get("doi")
        or paper_metadata.get("id")
        or paper_metadata.get("title")
    )

    if not identity:
        raise ValueError(
            "Paper must have a DOI, ID, or title."
        )

    normalized = str(identity).strip().lower()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()[:16]


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[str]:
    """
    Divide text into smaller chunks with overlapping context.
    """

    if not text:
        return []

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative "
            "and smaller than chunk size."
        )

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - chunk_overlap

    return chunks


def chunk_paper(
    pages: List[Dict],
    paper_metadata: Dict,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Dict]:
    """
    Chunk a research paper while preserving paper and page metadata.
    """

    if not paper_metadata.get("title"):
        raise ValueError("Paper title is required.")

    paper_id = generate_paper_id(paper_metadata)

    all_chunks = []

    for page in pages:

        page_text = page.get("text", "")

        chunks = chunk_text(
            page_text,
            chunk_size,
            chunk_overlap
        )

        for chunk_index, chunk in enumerate(chunks):

            all_chunks.append({
                "paper_id": paper_id,
                "title": paper_metadata.get("title"),
                "authors": paper_metadata.get("authors", []),
                "year": paper_metadata.get("year"),
                "doi": paper_metadata.get("doi"),
                "source": paper_metadata.get("source"),
                "pdf_url": paper_metadata.get("pdf_url"),
                "text": chunk,
                "page_number": page["page_number"],
                "chunk_index": chunk_index
            })

    return all_chunks


if __name__ == "__main__":

    from ingestion.pdf_loader import load_pdf
    from ingestion.text_cleaner import clean_text

    pdf_path = input(
        "Enter research paper PDF path: "
    ).strip().strip('"')

    try:

        pdf_data = load_pdf(pdf_path)

        # Temporary metadata for standalone testing.
        # In the integrated pipeline, this will come from unified search.
        paper_metadata = {
            "title": "Fully Convolutional Network for Automatic Road Extraction from Satellite Imagery",
            "authors": [
                "Alexander V. Buslaev",
                "Selim S. Seferbekov",
                "Vladimir I. Iglovikov",
                "Alexey A. Shvets"
            ],
            "year": 2018,
            "doi": "10.1109/CVPRW.2018.00035",
            "source": "arXiv",
            "pdf_url": "https://arxiv.org/pdf/1806.05182"
        }

        cleaned_pages = []

        for page in pdf_data["pages"]:

            cleaned_pages.append({
                "page_number": page["page_number"],
                "text": clean_text(page["text"])
            })

        chunks = chunk_paper(
            cleaned_pages,
            paper_metadata,
            chunk_size=1000,
            chunk_overlap=200
        )

        print("\nMetadata-aware Chunking Successful!")

        print("Paper ID:", chunks[0]["paper_id"] if chunks else "No chunks")
        print("Paper Title:", paper_metadata["title"])
        print("Total Pages:", len(cleaned_pages))
        print("Total Chunks:", len(chunks))

        if chunks:
            print("\nFirst Chunk Metadata:")
            for key, value in chunks[0].items():
                if key != "text":
                    print(f"{key}: {value}")

            print("\nFirst Chunk Preview:")
            print(chunks[0]["text"][:500])

    except Exception as error:
        print("Chunking Error:", error)
