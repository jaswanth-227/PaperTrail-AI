import re
import requests

from pathlib import Path
from urllib.parse import urlparse, unquote


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PAPERS_DIR = PROJECT_ROOT / "data" / "raw_papers"

RAW_PAPERS_DIR.mkdir(parents=True, exist_ok=True)

TIMEOUT = 60
CHUNK_SIZE = 1024 * 64


def sanitize_filename(title: str) -> str:
    """Convert a paper title into a Windows-safe filename."""

    title = title or "research_paper"

    title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title)
    title = re.sub(r"\s+", "_", title.strip())
    title = title.strip("._ ")

    return title[:150] or "research_paper"


def is_pdf_response(response) -> bool:
    """Check whether the HTTP response appears to contain a PDF."""

    content_type = response.headers.get("Content-Type", "").lower()

    if "application/pdf" in content_type:
        return True

    # Some repositories serve PDFs with generic content types.
    return response.content[:5] == b"%PDF-"


def download_pdf(paper: dict) -> dict:
    """
    Download an accessible research paper PDF.

    Expected paper fields:
        title
        pdf_url

    Returns download status, local path, and paper metadata.
    """

    title = paper.get("title") or "research_paper"
    pdf_url = paper.get("pdf_url")

    if not pdf_url:
        return {
            "success": False,
            "message": "No PDF URL available for this paper.",
            "file_path": None
        }

    parsed_url = urlparse(pdf_url)

    if parsed_url.scheme.lower() != "https":
        return {
            "success": False,
            "message": "Only HTTPS PDF URLs are accepted.",
            "file_path": None
        }

    filename = sanitize_filename(title) + ".pdf"
    file_path = RAW_PAPERS_DIR / filename

    if file_path.exists() and file_path.stat().st_size > 0:
        return {
            "success": True,
            "message": "PDF already exists locally.",
            "file_path": str(file_path),
            "file_size": file_path.stat().st_size
        }

    temporary_path = file_path.with_suffix(".pdf.part")

    try:
        headers = {
            "User-Agent": "PaperTrailAI/1.0 (Research Paper Downloader)"
        }

        with requests.get(
            pdf_url,
            headers=headers,
            stream=True,
            timeout=TIMEOUT,
            allow_redirects=True
        ) as response:

            response.raise_for_status()

            # Validate the actual final response URL too.
            if urlparse(response.url).scheme.lower() != "https":
                raise ValueError("Download redirected to a non-HTTPS URL.")

            # Check the first bytes before saving the file.
            stream = response.iter_content(chunk_size=CHUNK_SIZE)
            first_chunk = next(stream, b"")

            if not first_chunk.startswith(b"%PDF-"):
                raise ValueError(
                    "The URL did not return a valid PDF file."
                )

            total_size = 0

            with open(temporary_path, "wb") as pdf_file:

                pdf_file.write(first_chunk)
                total_size += len(first_chunk)

                for chunk in stream:
                    if chunk:
                        pdf_file.write(chunk)
                        total_size += len(chunk)

        if total_size == 0:
            raise ValueError("Downloaded PDF is empty.")

        temporary_path.replace(file_path)

        return {
            "success": True,
            "message": "PDF downloaded successfully.",
            "file_path": str(file_path),
            "file_size": total_size
        }

    except Exception as error:

        if temporary_path.exists():
            temporary_path.unlink()

        return {
            "success": False,
            "message": str(error),
            "file_path": None
        }


if __name__ == "__main__":

    print("PaperTrail AI - PDF Downloader")

    title = input("Enter paper title: ").strip()
    pdf_url = input("Enter PDF URL: ").strip()

    paper = {
        "title": title,
        "pdf_url": pdf_url
    }

    result = download_pdf(paper)

    print("\nDownload Result")
    print("------------------------------")
    print("Success:", result["success"])
    print("Message:", result["message"])
    print("File:", result["file_path"])

    if result.get("file_size"):
        print("Size:", result["file_size"], "bytes")
