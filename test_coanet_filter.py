from retrieval.reranker import search_with_reranking

paper_id = "0890a236fbd51675"

results = search_with_reranking(
    query="How does CoANet improve connectivity in road extraction?",
    candidate_k=20,
    top_k=5,
    paper_id=paper_id
)

print("\nCOANET FILTER TEST")
print("=" * 50)
print("Results:", len(results))

for result in results:
    print(
        "Paper:", result.get("title") or result.get("paper_title"),
        "| ID:", result.get("paper_id")
    )

print(
    "ALL MATCH:",
    all(result.get("paper_id") == paper_id for result in results)
)
