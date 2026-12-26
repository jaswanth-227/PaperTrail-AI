
from pypdf import PdfReader
from pathlib import Path


def load_pdf(pdf_path: str) -> dict:
    """
    Extract text and metadata from a research paper PDF.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    reader = PdfReader(str(pdf_path))

    metadata = reader.metadata

    paper_metadata = {
        "title": metadata.title if metadata else None,
        "author": metadata.author if metadata else None,
        "subject": metadata.subject if metadata else None,
        "total_pages": len(reader.pages)
    }

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        pages.append({
            "page_number": page_number,
            "text": text
        })

    full_text = "\n".join(
        page["text"] for page in pages
    )

    return {
        "metadata": paper_metadata,
        "pages": pages,
        "full_text": full_text
    }


if __name__ == "__main__":

    pdf_path = input("Enter research paper PDF path: ").strip()
    pdf_path = pdf_path.strip('"')

    try:
        result = load_pdf(pdf_path)

        print("\nPDF Extraction Successful!")
        print("Title:", result["metadata"]["title"])
        print("Author:", result["metadata"]["author"])
        print("Total Pages:", result["metadata"]["total_pages"])
        print("Extracted Characters:", len(result["full_text"]))

        print("\nFirst 1000 characters:")
        print(result["full_text"][:1000])

    except Exception as error:
        print("PDF Extraction Error:", error)
