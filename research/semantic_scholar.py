import os
import time
import requests
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/search"

API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY")

HEADERS = {}

if API_KEY:
    HEADERS["x-api-key"] = API_KEY
else:
    print("Warning: Semantic Scholar API key not found in .env")

MAX_RETRIES = 3
BASE_DELAY = 2
MAX_DELAY = 30

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def get_retry_delay(response, attempt: int) -> float:
    """
    Calculate retry delay using Retry-After when available.
    Otherwise, use exponential backoff.
    """

    retry_after = response.headers.get("Retry-After")

    if retry_after:
        try:
            return min(max(float(retry_after), 0), MAX_DELAY)
        except ValueError:
            try:
                retry_time = parsedate_to_datetime(retry_after)

                if retry_time.tzinfo is None:
                    retry_time = retry_time.replace(
                        tzinfo=timezone.utc
                    )

                delay = (
                    retry_time - datetime.now(timezone.utc)
                ).total_seconds()

                return min(max(delay, 0), MAX_DELAY)

            except (TypeError, ValueError, OverflowError):
                pass

    return min(BASE_DELAY * (2 ** attempt), MAX_DELAY)


def search_semantic_scholar(query: str, limit: int = 10) -> list:
    """
    Search academic papers using Semantic Scholar API.
    Includes retry handling for rate limits and temporary failures.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    limit = min(max(limit, 1), 100)

    params = {
        "query": query,
        "limit": limit,
        "fields": (
            "paperId,title,authors,year,abstract,"
            "externalIds,citationCount,openAccessPdf,"
            "publicationVenue,fieldsOfStudy"
        )
    }

    for attempt in range(MAX_RETRIES + 1):

        try:
            response = requests.get(
                BASE_URL,
                params=params,
                headers=HEADERS,
                timeout=30
            )

            if response.status_code in RETRYABLE_STATUS_CODES:

                if attempt < MAX_RETRIES:
                    delay = get_retry_delay(response, attempt)

                    print(
                        f"Semantic Scholar returned "
                        f"{response.status_code}. "
                        f"Retrying in {delay:.1f} seconds "
                        f"({attempt + 1}/{MAX_RETRIES})..."
                    )

                    time.sleep(delay)
                    continue

                print(
                    "Semantic Scholar request failed after "
                    f"{MAX_RETRIES} retries. "
                    f"Status code: {response.status_code}"
                )
                raise RuntimeError("Semantic Scholar request failed.")

            response.raise_for_status()

            data = response.json()
            papers = []

            for item in data.get("data", []):

                authors = [
                    author.get("name", "Unknown")
                    for author in item.get("authors", [])
                ]

                external_ids = item.get("externalIds") or {}
                open_access_pdf = item.get("openAccessPdf") or {}
                publication_venue = item.get("publicationVenue") or {}

                open_access_status = (
                    open_access_pdf.get("status") or ""
                ).upper()

                pdf_url = open_access_pdf.get("url")

                paper = {
                    "id": item.get("paperId"),
                    "title": item.get("title") or "Untitled",
                    "authors": authors,
                    "year": item.get("year"),
                    "doi": external_ids.get("DOI"),
                    "citations": item.get("citationCount", 0),
                    "abstract": (
                        item.get("abstract")
                        or "Abstract not available."
                    ),
                    "journal": publication_venue.get("name"),
                    "is_open_access": (
                        bool(pdf_url)
                        or open_access_status in {
                            "GOLD",
                            "GREEN",
                            "HYBRID",
                            "BRONZE"
                        }
                    ),
                    "pdf_url": pdf_url,
                    "categories": item.get("fieldsOfStudy") or [],
                    "source": "Semantic Scholar"
                }

                papers.append(paper)

            return papers

        except requests.exceptions.HTTPError as error:

            status_code = (
                error.response.status_code
                if error.response is not None
                else None
            )

            if status_code == 403:
                print(
                    "Access forbidden. Check your Semantic Scholar "
                    "API key and access permissions."
                )
            else:
                print(f"Semantic Scholar HTTP error: {error}")

            raise RuntimeError("Semantic Scholar request failed.")

        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError
        ) as error:

            if attempt < MAX_RETRIES:
                delay = min(
                    BASE_DELAY * (2 ** attempt),
                    MAX_DELAY
                )

                print(
                    f"Temporary network error: {error}. "
                    f"Retrying in {delay} seconds..."
                )

                time.sleep(delay)
                continue

            print(
                "Semantic Scholar connection failed after "
                f"{MAX_RETRIES} retries: {error}"
            )
            raise RuntimeError("Semantic Scholar request failed.")

        except requests.exceptions.RequestException as error:
            print(f"Semantic Scholar API error: {error}")
            raise RuntimeError("Semantic Scholar request failed.")

        except ValueError as error:
            print(f"Semantic Scholar response error: {error}")
            raise RuntimeError("Semantic Scholar request failed.")

    raise RuntimeError("Semantic Scholar request failed.")


if __name__ == "__main__":

    research_topic = (
        "Deep learning based road extraction "
        "from satellite imagery"
    )

    results = search_semantic_scholar(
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
