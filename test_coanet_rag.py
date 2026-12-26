
from generation.rag_chain import generate_answer


# --------------------------------------------------
# 1. Test configuration
# --------------------------------------------------

PAPER_ID = "0890a236fbd51675"

QUESTION = (
    "How does CoANet improve connectivity in road extraction, "
    "and what role does its connectivity attention mechanism play?"
)


# --------------------------------------------------
# 2. Run paper-specific RAG
# --------------------------------------------------

print("=" * 65)
print("COANET PAPER-SPECIFIC RAG TEST")
print("=" * 65)

result = generate_answer(
    query=QUESTION,
    paper_id=PAPER_ID
)


# --------------------------------------------------
# 3. Display generated answer
# --------------------------------------------------

print("\nGENERATED ANSWER")
print("-" * 65)

print(result["answer"])

print("\nGENERATION FINISH REASON")
print("-" * 65)

print(result.get("finish_reason"))


# --------------------------------------------------
# 4. Display aggregated source information
# --------------------------------------------------

print("\nRETRIEVED SOURCES")
print("-" * 65)

for index, source in enumerate(
    result["sources"],
    start=1
):

    print(f"\nSOURCE {index}")

    print("Title:", source.get("paper_title"))
    print("Paper ID:", source.get("paper_id"))
    print("Authors:", source.get("authors"))
    print("Year:", source.get("year"))
    print("DOI:", source.get("doi"))
    print("Source:", source.get("source"))
    print("PDF URL:", source.get("pdf_url"))

    print("Pages:", source.get("pages"))

    print("\nRetrieved Chunks:")

    for chunk in source.get("chunks", []):

        print(
            "Page:", chunk.get("page_number"),
            "| Chunk:", chunk.get("chunk_index"),
            "| Rerank Score:", chunk.get("rerank_score")
        )


# --------------------------------------------------
# 5. Verify paper-level filtering
# --------------------------------------------------

print("\nPAPER FILTERING VALIDATION")
print("-" * 65)

retrieved_chunks = result["retrieved_chunks"]

all_coanet = (
    len(retrieved_chunks) > 0
    and all(
        str(chunk.get("paper_id")) == PAPER_ID
        for chunk in retrieved_chunks
    )
)

print("Selected Paper ID:", PAPER_ID)
print("Retrieved Chunks:", len(retrieved_chunks))
print("ALL RETRIEVED CHUNKS ARE COANET:", all_coanet)


# --------------------------------------------------
# 6. Display citation validation
# --------------------------------------------------

print("\nCITATION VALIDATION")
print("-" * 65)

citation_report = result["citation_report"]

print("Total Citations:",
      citation_report.get("total_citations"))

print("Valid Citations:",
      citation_report.get("valid_citations"))

print("Invalid Citations:",
      len(citation_report.get("invalid_citations", [])))

print("Citation Validity:",
      citation_report.get("citation_validity"), "%")

print("Citation Coverage:",
      citation_report.get("citation_coverage"), "%")

print("Citation Status:",
      citation_report.get("status"))

print("Citation Message:",
      citation_report.get("message"))


# --------------------------------------------------
# 7. Display invalid citations
# --------------------------------------------------

invalid_citations = citation_report.get(
    "invalid_citations", []
)

if invalid_citations:

    print("\nINVALID CITATIONS")
    print("-" * 65)

    for citation in invalid_citations:

        print("Citation:", citation.get("citation_text"))
        print("Reason:", citation.get("reason"))
        print()


# --------------------------------------------------
# 8. Display uncited paragraphs
# --------------------------------------------------

uncited_paragraphs = citation_report.get(
    "uncited_paragraphs", []
)

if uncited_paragraphs:

    print("\nUNCITED PARAGRAPHS")
    print("-" * 65)

    for paragraph in uncited_paragraphs:
        print("-", paragraph)


# --------------------------------------------------
# 9. Debug: First aggregated source
# --------------------------------------------------

print("\nDEBUG: FIRST SOURCE")
print("-" * 65)

if result["sources"]:
    print(result["sources"][0])
else:
    print("No sources available.")


# --------------------------------------------------
# 10. Debug: First retrieved chunk
# --------------------------------------------------

print("\nDEBUG: FIRST RETRIEVED CHUNK")
print("-" * 65)

if retrieved_chunks:
    print(retrieved_chunks[0])
else:
    print("No retrieved chunks available.")


# --------------------------------------------------
# 11. Final test summary
# --------------------------------------------------

print("\n" + "=" * 65)
print("COANET RAG TEST SUMMARY")
print("=" * 65)

print("Paper Filtering:", "PASSED" if all_coanet else "FAILED")

print(
    "Source Metadata:",
    "PASSED" if (
        result["sources"]
        and result["sources"][0].get("paper_id") == PAPER_ID
    ) else "FAILED"
)

print(
    "Citation Validation:",
    citation_report.get("status")
)

print(
    "Retrieved Chunks:",
    len(retrieved_chunks)
)

print("=" * 65)
