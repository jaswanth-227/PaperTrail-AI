"""Find papers online and add the accessible PDFs to the library."""

import logging
import re
import time
from pathlib import Path

from embeddings.embedder import generate_embeddings
from ingestion.chunking import chunk_paper, generate_paper_id
from ingestion.pdf_loader import load_pdf
from ingestion.text_cleaner import clean_text
from research.arxiv_search import search_arxiv
from research.openalex import search_openalex
from research.pdf_downloader import download_pdf
from research.semantic_reranker import rerank_papers
from research.semantic_scholar import search_semantic_scholar
from research.unified_search import (
    filter_relevant_papers, normalize_doi, normalize_title,
    rank_papers, remove_duplicates
)
from retrieval.bm25_retriever import load_chunks
from vectorstore.database import (
    create_collection, get_qdrant_client, store_embeddings
)

log = logging.getLogger("papertrail")

# Lower than unified_search's default of 45, because the reranker below
# does the real filtering and short queries match few title words.
MIN_KEYWORD_SCORE = 25.0
# Starting value, not calibrated: abstracts score differently from passages.
MIN_PAPER_SCORE = 0.2
MAX_PAPERS_SHOWN = 5
MAX_PAPERS_INGESTED = 2
# Limits that protect the Gemini quota.
MAX_PAGES = 40
MAX_CHUNKS = 150
MIN_TEXT_CHARS = 2000
# Gemini's free tier allows 100 embeddings a minute, and every chunk
# counts as one. 20 every 15 seconds leaves room for search queries.
EMBED_BATCH = 20
EMBED_INTERVAL = 15.0
EMBED_RETRIES = 4

_last_batch = 0.0


def embed_paced(chunks: list, title: str, notify=log.info) -> list:
    """Embed in small batches, waiting when the minute limit is hit."""

    global _last_batch
    embedded = []

    for start in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[start:start + EMBED_BATCH]

        for attempt in range(EMBED_RETRIES + 1):
            wait = EMBED_INTERVAL - (time.monotonic() - _last_batch)
            if wait > 0:
                time.sleep(wait)
            _last_batch = time.monotonic()

            try:
                embedded.extend(generate_embeddings(batch, title=title))
                break
            except Exception as error:
                text = str(error)
                limited = "429" in text or "RESOURCE_EXHAUSTED" in text
                # A daily limit will not clear by waiting.
                if not limited or "PerDay" in text or attempt == EMBED_RETRIES:
                    raise
                found = re.search(r"retry in ([\d.]+)s", text)
                delay = float(found.group(1)) + 2 if found else 60.0
                notify(f"Gemini limit reached. Waiting {delay:.0f} seconds...")
                time.sleep(delay)

        notify(f"Embedded {len(embedded)} of {len(chunks)} chunks")

    return embedded


def short_reason(error) -> str:
    text = str(error)

    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return "Usage limit reached. Try again later."

    return text[:200]


def find_papers(query: str, per_source: int = 10,
                max_results: int = MAX_PAPERS_SHOWN) -> tuple:
    """Return (papers, errors). errors lists sources that failed."""

    found, errors = [], []

    for name, search in (
        ("OpenAlex", search_openalex),
        ("Semantic Scholar", search_semantic_scholar),
        ("arXiv", search_arxiv)
    ):
        try:
            found.extend(search(query, limit=per_source))
        except Exception as error:
            log.warning("%s failed: %s", name, error)
            errors.append(f"{name}: {error}")

    candidates = rank_papers(
        filter_relevant_papers(
            remove_duplicates(found), query, min_score=MIN_KEYWORD_SCORE
        ),
        query
    )

    if not candidates:
        return [], errors

    ranked = rerank_papers(
        query=query, papers=candidates, top_k=max(10, max_results)
    )

    if not ranked:
        errors.append("Cohere: could not check paper relevance.")
        return [], errors

    relevant = [p for p in ranked if p["semantic_score"] >= MIN_PAPER_SCORE]

    return relevant[:max_results], errors


def stored_chunks() -> list:
    """All chunks, or none on a new install with no library yet."""

    try:
        return load_chunks()
    except (FileNotFoundError, ValueError):
        return []


def indexed_identities() -> set:
    """IDs, DOIs and titles of the papers already in Qdrant."""

    identities = set()

    for chunk in stored_chunks():
        identities.add(chunk.get("paper_id"))
        identities.add(normalize_doi(chunk.get("doi")))
        identities.add(normalize_title(chunk.get("title")))

    identities.discard(None)
    identities.discard("")

    return identities


def library_titles() -> list:
    return sorted({c["title"] for c in stored_chunks() if c.get("title")})


def is_indexed(paper: dict, identities: set) -> bool:
    return any(
        value and value in identities
        for value in (
            generate_paper_id(paper),
            normalize_doi(paper.get("doi")),
            normalize_title(paper.get("title"))
        )
    )


def secure_url(url):
    """arXiv returns http links, which the downloader rejects."""

    if url and url.startswith("http://arxiv.org/"):
        return "https://" + url[len("http://"):]

    return url


def ingest_paper(paper: dict, notify=log.info) -> str:
    """Download, extract, chunk, embed and store. Returns chunk count text."""

    download = download_pdf(paper)

    if not download["success"]:
        raise ValueError(f"PDF not downloaded: {download['message']}")

    try:
        pages = load_pdf(download["file_path"])["pages"]
    except Exception as error:
        # A damaged file must not be reused next time.
        Path(download["file_path"]).unlink(missing_ok=True)
        raise ValueError(f"PDF could not be read: {error}")

    if len(pages) > MAX_PAGES:
        raise ValueError(f"Skipped: {len(pages)} pages (limit {MAX_PAGES}).")

    pages = [
        {"page_number": p["page_number"], "text": clean_text(p["text"])}
        for p in pages
    ]

    if sum(len(p["text"]) for p in pages) < MIN_TEXT_CHARS:
        raise ValueError("PDF has too little extractable text (a scan?).")

    chunks = chunk_paper(pages, paper)

    if len(chunks) > MAX_CHUNKS:
        raise ValueError(f"Skipped: {len(chunks)} chunks (limit {MAX_CHUNKS}).")

    embedded = embed_paced(chunks, paper["title"], notify)

    client = get_qdrant_client()

    try:
        create_collection(client)
        store_embeddings(client, embedded)
    finally:
        client.close()

    return f"Full text indexed ({len(chunks)} chunks)"


def ingest_papers(papers: list, notify=log.info,
                  max_added: int = MAX_PAPERS_INGESTED) -> int:
    """
    Set paper["status"] for every paper and return how many were added.
    """

    identities = indexed_identities()
    added = 0

    for paper in papers:
        paper["pdf_url"] = secure_url(paper.get("pdf_url"))

        if is_indexed(paper, identities):
            paper["status"] = "Already in your library"
        elif not paper.get("pdf_url"):
            paper["status"] = "Abstract only: no PDF link"
        elif added >= max_added:
            paper["status"] = "Not added (limit reached)"
        else:
            try:
                paper["status"] = ingest_paper(paper, notify)
                added += 1
            except Exception as error:
                log.warning("Ingestion failed: %s", error)
                paper["status"] = f"Not indexed. {short_reason(error)}"

    return added
