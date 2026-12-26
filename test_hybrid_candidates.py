
from retrieval.hybrid_retriever import hybrid_search


FCN_PAPER_ID = "6731ced4d4ca7cab"
COANET_PAPER_ID = "0890a236fbd51675"

QUESTION = (
    "Compare Fully Convolutional Network FCN and CoANet "
    "architectures for road extraction from satellite imagery, "
    "including segmentation, feature extraction, "
    "connectivity attention and road continuity."
)


print("=" * 65)
print("HYBRID RETRIEVAL CANDIDATE ANALYSIS")
print("=" * 65)

results = hybrid_search(
    query=QUESTION,
    top_k=30
)

print("\nTOTAL HYBRID CANDIDATES:", len(results))

fcn_results = []
coanet_results = []
other_results = []

for chunk in results:

    paper_id = chunk.get("paper_id")

    if paper_id == FCN_PAPER_ID:
        fcn_results.append(chunk)

    elif paper_id == COANET_PAPER_ID:
        coanet_results.append(chunk)

    else:
        other_results.append(chunk)


print("\nFCN CANDIDATES:", len(fcn_results))
print("COANET CANDIDATES:", len(coanet_results))
print("OTHER CANDIDATES:", len(other_results))


print("\n" + "=" * 65)
print("CANDIDATE DETAILS")
print("=" * 65)

for index, chunk in enumerate(results, start=1):

    print(f"\nCandidate {index}")

    print(
        "Title:",
        chunk.get("paper_title") or chunk.get("title")
    )

    print("Paper ID:", chunk.get("paper_id"))
    print("Page:", chunk.get("page_number"))
    print("Chunk:", chunk.get("chunk_index"))
    print("RRF Score:", chunk.get("rrf_score"))


print("\n" + "=" * 65)
print("RETRIEVAL DIAGNOSIS")
print("=" * 65)

print("FCN available:", len(fcn_results) > 0)
print("CoANet available:", len(coanet_results) > 0)

print(
    "BOTH PAPERS IN HYBRID CANDIDATES:",
    len(fcn_results) > 0 and len(coanet_results) > 0
)
