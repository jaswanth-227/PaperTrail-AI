from generation.rag_chain import generate_answer

query = "Compare FCN and CoANet architectures for road extraction."

print("\nRunning Comparison RAG Test...")
print("=" * 70)

result = generate_answer(query)

print("\nGENERATED ANSWER")
print("=" * 70)
print(result["answer"])

print("\nRETRIEVED SOURCES")
print("=" * 70)

for source in result["sources"]:
    print("\nPaper:", source["paper_title"])
    print("Paper ID:", source["paper_id"])
    print("Pages:", source["pages"])
    print("Chunks:", source["chunks"])

print("\nCITATION VALIDATION")
print("=" * 70)
print(result["citation_report"])

print("\nFINISH REASON:", result["finish_reason"])