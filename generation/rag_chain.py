import os
import time

from dotenv import load_dotenv
from groq import (
    Groq,
    RateLimitError,
    APIStatusError,
    APIConnectionError
)

from retrieval.reranker import search_with_reranking

from generation.prompts import (
    SYSTEM_PROMPT,
    build_rag_prompt
)

from evaluation.citation_validator import validate_citations


# --------------------------------------------------
# 1. Load Groq API key
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found in .env file"
    )


# --------------------------------------------------
# 2. Initialize Groq client
# --------------------------------------------------

client = Groq(api_key=API_KEY)

MODEL_NAME = "openai/gpt-oss-120b"

# Normal RAG answer generation
MAX_COMPLETION_TOKENS = 2000

# API retry configuration
MAX_RETRIES = 4


# --------------------------------------------------
# 3. Generate response with retry handling
# --------------------------------------------------

def generate_with_retry(
    messages: list,
    max_retries: int = MAX_RETRIES,
    response_format: dict = None,
    max_completion_tokens: int = None,
    reasoning_effort: str = None
):
    """
    Generate a Groq response with retry handling.

    Supports:
    - Normal text generation
    - Structured JSON Schema generation
    - Custom completion token limits
    - Optional reasoning effort
    - Rate-limit errors
    - Temporary server errors
    - Connection errors

    Uses exponential backoff.
    """

    token_limit = (
        max_completion_tokens
        if max_completion_tokens is not None
        else MAX_COMPLETION_TOKENS
    )

    request_args = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_completion_tokens": token_limit
    }

    if response_format is not None:
        request_args["response_format"] = response_format

    if reasoning_effort is not None:
        request_args["extra_body"] = {
            "reasoning_effort": reasoning_effort
        }

    for attempt in range(max_retries + 1):

        try:

            response = client.chat.completions.create(
                **request_args
            )

            return response

        except RateLimitError as error:

            # A daily limit will not clear within a few seconds.
            daily = "tokens per day" in str(error).lower()

            if daily or attempt == max_retries:
                raise

            wait_time = min(2 ** attempt, 30)

            print(
                f"\nGroq rate limit reached. "
                f"Retrying in {wait_time} seconds "
                f"({attempt + 1}/{max_retries})..."
            )

            time.sleep(wait_time)

        except APIStatusError as error:

            if error.status_code not in (
                500, 502, 503, 504
            ):
                raise

            if attempt == max_retries:
                raise

            wait_time = min(2 ** attempt, 30)

            print(
                f"\nGroq server error ({error.status_code}). "
                f"Retrying in {wait_time} seconds "
                f"({attempt + 1}/{max_retries})..."
            )

            time.sleep(wait_time)

        except APIConnectionError:

            if attempt == max_retries:
                raise

            wait_time = min(2 ** attempt, 30)

            print(
                f"\nGroq connection error. "
                f"Retrying in {wait_time} seconds "
                f"({attempt + 1}/{max_retries})..."
            )

            time.sleep(wait_time)

    raise RuntimeError(
        "Groq generation failed after maximum retries."
    )


# --------------------------------------------------
# 4. Collect unique source information
# --------------------------------------------------

def collect_sources(retrieved_chunks: list) -> list:
    """
    Collect unique research-paper sources.

    Preserves:
    - Paper ID
    - Paper title
    - Authors
    - Year
    - DOI
    - Source
    - PDF URL
    - Page numbers
    - Chunk references
    """

    sources = {}
    source_order = []

    for chunk in retrieved_chunks:

        paper_title = (
            chunk.get("paper_title")
            or chunk.get("title")
            or "Unknown Research Paper"
        )

        paper_id = chunk.get("paper_id")

        # Identify each paper uniquely.
        source_paper_id = (
            paper_id
            or chunk.get("doi")
            or paper_title
        )

        source_paper_id = str(
            source_paper_id
        ).strip().lower()

        if source_paper_id not in sources:

            sources[source_paper_id] = {
                "paper_id": paper_id,
                "paper_title": paper_title,
                "authors": chunk.get("authors") or [],
                "year": chunk.get("year"),
                "doi": chunk.get("doi"),
                "source": chunk.get("source"),
                "pdf_url": chunk.get("pdf_url"),
                "pages": [],
                "chunks": []
            }

            source_order.append(source_paper_id)

        source = sources[source_paper_id]

        page = chunk.get("page_number")
        chunk_index = chunk.get("chunk_index")

        # Collect unique page numbers.
        if page is not None and page not in source["pages"]:
            source["pages"].append(page)

        # Collect chunk references.
        if chunk_index is not None:

            source["chunks"].append({
                "page_number": page,
                "chunk_index": chunk_index,
                "rerank_score": chunk.get("rerank_score")
            })

    return [
        sources[source_paper_id]
        for source_paper_id in source_order
    ]


# --------------------------------------------------
# 5. Generate answer using retrieved context
# --------------------------------------------------

def generate_answer(
    query: str,
    paper_id: str = None,
    retrieved_chunks: list = None
) -> dict:
    """
    Complete RAG pipeline:

        Hybrid Retrieval
            -> Semantic Reranking
            -> Prompt Construction
            -> Groq Generation with Retry
            -> Citation Validation
            -> Source Collection

    Args:
        query: User's research question.
        paper_id: Optional paper ID to restrict retrieval
                  to a particular research paper.
        retrieved_chunks: Optional passages already retrieved
                          and checked; skips a second search.

    Returns:
        answer
        sources
        retrieved_chunks
        citation_report
        finish_reason
    """

    if not query or not query.strip():
        raise ValueError("Question cannot be empty")

    if paper_id is not None:

        paper_id = str(paper_id).strip()

        if not paper_id:
            paper_id = None

    # Step 1: Retrieve and rerank chunks

    print("\nRetrieving relevant research-paper chunks...")

    if paper_id:

        print("Paper-level filtering enabled.")
        print("Selected Paper ID:", paper_id)

    else:

        print("Searching across all research papers.")

    if retrieved_chunks is None:

        retrieved_chunks = search_with_reranking(
            query=query,
            candidate_k=30,
            top_k=6,
            paper_id=paper_id
        )

    # Handle empty retrieval results

    if not retrieved_chunks:

        return {
            "answer": "No relevant research-paper information found.",
            "sources": [],
            "retrieved_chunks": [],
            "citation_report": {
                "total_citations": 0,
                "valid_citations": 0,
                "invalid_citations": [],
                "citation_validity": 0.0,
                "status": "NO_CITATIONS",
                "message": "No retrieved context available.",
                "total_paragraphs": 0,
                "cited_paragraphs": 0,
                "uncited_paragraphs": [],
                "citation_coverage": 0.0
            },
            "finish_reason": None
        }

    print(
        "\nRetrieved and reranked chunks:",
        len(retrieved_chunks)
    )

    # Safety check for paper-level filtering.

    if paper_id:

        mismatched_chunks = [
            chunk
            for chunk in retrieved_chunks
            if chunk.get("paper_id") != paper_id
        ]

        if mismatched_chunks:

            raise ValueError(
                "Paper-level filtering failed: "
                "retrieved chunks contain mismatched paper IDs."
            )

    # Step 2: Build RAG prompt

    print("\nBuilding RAG prompt...")

    prompt = build_rag_prompt(
        query=query,
        retrieved_chunks=retrieved_chunks
    )

    # Step 3: Generate answer using Groq

    print("\nGenerating answer using Groq...")

    response = generate_with_retry(
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_completion_tokens=MAX_COMPLETION_TOKENS
    )

    answer = response.choices[0].message.content or ""

    # The model sometimes cites with 【 】, which the citation
    # validator and faithfulness judge do not handle.
    answer = answer.replace("\u3010", "[").replace("\u3011", "]")

    finish_reason = response.choices[0].finish_reason

    if not answer.strip():

        raise ValueError(
            "Groq returned an empty RAG answer."
        )

    # Check whether generation reached the token limit.

    if finish_reason == "length":

        print(
            "\nWARNING: Groq stopped generation because "
            "the completion token limit was reached."
        )

    elif finish_reason != "stop":

        print(
            "\nGeneration finished with reason:",
            finish_reason
        )

    # Step 4: Validate generated citations

    print("\nValidating generated citations...")

    citation_report = validate_citations(
        answer=answer,
        retrieved_chunks=retrieved_chunks
    )

    # Step 5: Collect source information

    print("\nCollecting research-paper sources...")

    sources = collect_sources(retrieved_chunks)

    # Step 6: Return complete RAG output

    return {
        "answer": answer,
        "sources": sources,

        # Expose retrieved context for evaluation.
        "retrieved_chunks": retrieved_chunks,

        # Citation validation report.
        "citation_report": citation_report,

        # Groq generation completion status.
        "finish_reason": finish_reason
    }


# --------------------------------------------------
# 6. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    query = input(
        "\nAsk your research question: "
    )

    paper_id_input = input(
        "\nEnter Paper ID to restrict search "
        "(press Enter for all papers): "
    ).strip()

    selected_paper_id = paper_id_input or None

    try:

        result = generate_answer(
            query=query,
            paper_id=selected_paper_id
        )

        # Display generated answer

        print("\n" + "=" * 70)
        print("PAPERTRAIL AI - GENERATED ANSWER")
        print("=" * 70)

        print("\n", result["answer"])

        print(
            "\nGeneration Finish Reason:",
            result["finish_reason"]
        )

        # Display source information

        print("\n" + "=" * 70)
        print("RESEARCH PAPER SOURCES")
        print("=" * 70)

        for index, source in enumerate(
            result["sources"],
            start=1
        ):

            print(f"\nSource {index}")

            print("Paper ID:", source["paper_id"])
            print("Paper:", source["paper_title"])
            print("Authors:", source["authors"])
            print("Year:", source["year"])
            print("DOI:", source["doi"])
            print("Source:", source["source"])
            print("PDF:", source["pdf_url"])

            print("Pages:", source["pages"])

            print("Retrieved Chunks:")

            for chunk in source["chunks"]:

                print(
                    f"  Page {chunk['page_number']}, "
                    f"Chunk {chunk['chunk_index']}, "
                    f"Rerank Score: {chunk['rerank_score']}"
                )

        # Display citation validation report

        report = result["citation_report"]

        print("\n" + "=" * 70)
        print("CITATION VALIDATION REPORT")
        print("=" * 70)

        print(
            "Total Citations:",
            report["total_citations"]
        )

        print(
            "Valid Citations:",
            report["valid_citations"]
        )

        print(
            "Citation Validity:",
            str(report["citation_validity"]) + "%"
        )

        print(
            "Citation Coverage:",
            str(report.get("citation_coverage", 0.0)) + "%"
        )

        print(
            "Status:",
            report["status"]
        )

        print(
            "Message:",
            report["message"]
        )

        if report["invalid_citations"]:

            print("\nInvalid Citations:")

            for citation in report["invalid_citations"]:

                print(
                    citation["citation_text"]
                )

                print(
                    "Reason:",
                    citation["reason"]
                )

        if report.get("uncited_paragraphs"):

            print("\nUncited Paragraphs:")

            for paragraph in report["uncited_paragraphs"]:
                print("-", paragraph)

        print(
            "\nRetrieved chunks available for evaluation:",
            len(result["retrieved_chunks"])
        )

        print("\nRAG Generation Completed Successfully!")

    except Exception as error:

        print("\nRAG Generation Error:", error)