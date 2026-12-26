
from qdrant_client import QdrantClient

COLLECTION_NAME = "research_papers"

client = QdrantClient(
    path="data/vectorstore"
)

# Get collection information
info = client.get_collection(COLLECTION_NAME)

print("\n========== QDRANT COLLECTION ==========")
print("Collection:", COLLECTION_NAME)
print("Total points:", info.points_count)

# Retrieve all stored points
all_points = []
offset = None

while True:
    points, next_offset = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=100,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )

    all_points.extend(points)

    if next_offset is None:
        break

    offset = next_offset

print("Retrieved points:", len(all_points))

# Display every chunk
for i, point in enumerate(all_points, start=1):

    payload = point.payload or {}

    print("\n" + "=" * 80)
    print(f"CHUNK {i}")
    print("=" * 80)

    print("Point ID:", point.id)
    print("Paper ID:", payload.get("paper_id"))
    print("Title:", payload.get("paper_title") or payload.get("title"))
    print("Authors:", payload.get("authors"))
    print("Year:", payload.get("year"))
    print("Page Number:", payload.get("page_number"))
    print("Chunk Index:", payload.get("chunk_index"))

    print("\nCHUNK TEXT:")
    print(payload.get("text", "No text found"))

client.close()
 