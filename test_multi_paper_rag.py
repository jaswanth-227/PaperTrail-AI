
from generation.rag_chain import generate_answer


# --------------------------------------------------
# 1. Test configuration
# --------------------------------------------------

FCN_PAPER_ID = "6731ced4d4ca7cab"

COANET_PAPER_ID = "0890a236fbd51675"

QUESTION = (
    "Compare the approaches used by Fully Convolutional Networks "
    "(FCN) and CoANet for road extraction from satellite imagery. "
    "Explain how each architecture works and how CoANet addresses "
    "road connectivity compared with FCN."
)


# --------------------------------------------------
# 2. Run multi-paper RAG
# --------------------------------------------------

print("=" * 70)
print("PAPERTRAIL AI - MULTI-PAPER RAG TEST")
print("=" * 70)

print("\nSelected Papers:")
print("1. FCN:", FCN_PAPER_ID)
print("2. CoANet:", COANET_PAPER_ID)

print("\nQuestion:")
print(QUESTION)

# No paper_id filter: search across all papers.

result = generate_answer(
    query=QUESTION
)


# --------------------------------------------------
# 3. Display generated answer
# --------------------------------------------------

print("\n" + "=" * 70)
print("GENERATED COMPARATIVE ANSWER")
print("=" * 70)

print(result["answer"])

print("\nGeneration Finish Reason:")
print(result.get("finish_reason"))


# --------------------------------------------------
# 4. Display retrieved sources
# --------------------------------------------------

print("\n" + "=" * 70)
print("RETRIEVED RESEARCH PAPERS")
print("=" * 70)

for index, source in enumerate(
    result["sources"],
    start=1
):

    print(f"\nSOURCE {index}")

    print("Title:", source.get("paper_title"))
    print("Paper ID:", source.get("paper_id"))
    print("Pages:", source.get("pages"))

    print("Chunks:")

    for chunk in source.get("chunks", []):

        print(
            "Page:", chunk.get("page_number"),
            "| Chunk:", chunk.get("chunk_index"),
            "| Rerank Score:", chunk.get("rerank_score")
        )


# --------------------------------------------------
# 5. Verify multi-paper retrieval
# --------------------------------------------------

print("\n" + "=" * 70)
print("MULTI-PAPER RETRIEVAL VALIDATION")
print("=" * 70)

retrieved_chunks = result["retrieved_chunks"]

retrieved_paper_ids = {
    chunk.get("paper_id")
    for chunk in retrieved_chunks
}

print("Total Retrieved Chunks:", len(retrieved_chunks))

print("\nDistinct Paper IDs Retrieved:")

for paper_id in retrieved_paper_ids:
    print("-", paper_id)

fcn_found = FCN_PAPER_ID in retrieved_paper_ids

coanet_found = COANET_PAPER_ID in retrieved_paper_ids

print("\nFCN Retrieved:", fcn_found)
print("CoANet Retrieved:", coanet_found)

print(
    "BOTH PAPERS RETRIEVED:",
    fcn_found and coanet_found
)


# --------------------------------------------------
# 6. Verify source metadata
# --------------------------------------------------

print("\n" + "=" * 70)
print("SOURCE METADATA VALIDATION")
print("=" * 70)

source_paper_ids = {
    source.get("paper_id")
    for source in result["sources"]
}

print("Source Paper IDs:", source_paper_ids)

print(
    "FCN Source Present:",
    FCN_PAPER_ID in source_paper_ids
)

print(
    "CoANet Source Present:",
    COANET_PAPER_ID in source_paper_ids
)


# --------------------------------------------------
# 7. Citation validation
# --------------------------------------------------

print("\n" + "=" * 70)
print("CITATION VALIDATION")
print("=" * 70)

citation_report = result["citation_report"]

print(
    "Total Citations:",
    citation_report.get("total_citations")
)

print(
    "Valid Citations:",
    citation_report.get("valid_citations")
)

print(
    "Invalid Citations:",
    len(citation_report.get("invalid_citations", []))
)

print(
    "Citation Validity:",
    citation_report.get("citation_validity"),
    "%"
)

print(
    "Citation Coverage:",
    citation_report.get("citation_coverage"),
    "%"
)

print(
    "Citation Status:",
    citation_report.get("status")
)

if citation_report.get("invalid_citations"):

    print("\nInvalid Citations:")

    for citation in citation_report["invalid_citations"]:

        print(
            citation.get("citation_text"),
            "| Reason:",
            citation.get("reason")
        )


# --------------------------------------------------
# 8. Final test summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("MULTI-PAPER RAG TEST SUMMARY")
print("=" * 70)

print("FCN Retrieval:", "PASSED" if fcn_found else "NOT RETRIEVED")

print(
    "CoANet Retrieval:",
    "PASSED" if coanet_found else "NOT RETRIEVED"
)

print(
    "Multi-Paper Retrieval:",
    "PASSED" if fcn_found and coanet_found else "INCOMPLETE"
)

print(
    "Citation Validation:",
    citation_report.get("status")
)

print("Retrieved Chunks:", len(retrieved_chunks))

print("=" * 70)
