
import json
import uuid
import hashlib

from pathlib import Path

from qdrant_client import QdrantClient, models


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VECTOR_DB_PATH = PROJECT_ROOT / "data" / "vectorstore"
COLLECTION_NAME = "research_papers"

VECTOR_SIZE = 768
BATCH_SIZE = 20

EMBEDDINGS_FILE = (
    PROJECT_ROOT / "data" / "processed" / "embedded_chunks.json"
)


# --------------------------------------------------
# 1. Qdrant connection
# --------------------------------------------------

def get_qdrant_client():
    """Connect to local Qdrant storage."""

    VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)

    return QdrantClient(path=str(VECTOR_DB_PATH))


# --------------------------------------------------
# 2. Create collection
# --------------------------------------------------

def create_collection(client):
    """Create collection if it does not exist."""

    if client.collection_exists(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' already exists.")
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )

    print(f"Collection '{COLLECTION_NAME}' created successfully!")


# --------------------------------------------------
# 3. Load embeddings
# --------------------------------------------------

def load_embeddings():
    """Load metadata-aware embeddings from JSON."""

    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(
            f"Embeddings file not found: {EMBEDDINGS_FILE}"
        )

    with open(EMBEDDINGS_FILE, "r", encoding="utf-8") as file:
        embedded_chunks = json.load(file)

    if not isinstance(embedded_chunks, list):
        raise ValueError("Embedding file must contain a JSON list.")

    return embedded_chunks


# --------------------------------------------------
# 4. Generate deterministic Qdrant point ID
# --------------------------------------------------

def generate_point_id(chunk):
    """
    Generate a stable UUID for each paper chunk.

    The same paper, page and chunk index always
    produce the same Qdrant point ID.
    """

    paper_id = chunk.get("paper_id")

    if not paper_id:
        identity = (
            chunk.get("doi")
            or chunk.get("title")
            or "unknown_paper"
        )

        paper_id = hashlib.sha256(
            str(identity).strip().lower().encode("utf-8")
        ).hexdigest()[:16]

    identity = (
        f"{paper_id}:"
        f"{chunk['page_number']}:"
        f"{chunk['chunk_index']}"
    )

    return str(
        uuid.uuid5(uuid.NAMESPACE_URL, identity)
    )


# --------------------------------------------------
# 5. Store embeddings in Qdrant
# --------------------------------------------------

def store_embeddings(client, embedded_chunks):
    """
    Upload embedded chunks with complete paper metadata.
    """

    if not embedded_chunks:
        print("No embeddings available to store.")
        return

    total_chunks = len(embedded_chunks)

    for start in range(0, total_chunks, BATCH_SIZE):

        batch = embedded_chunks[start:start + BATCH_SIZE]

        points = []

        for index, chunk in enumerate(batch, start=start):

            vector = chunk.get("embedding")

            if not vector:
                raise ValueError(
                    f"Missing embedding at chunk {index}"
                )

            if len(vector) != VECTOR_SIZE:
                raise ValueError(
                    f"Invalid vector dimensions at chunk {index}. "
                    f"Expected {VECTOR_SIZE}, got {len(vector)}"
                )

            required_fields = [
                "text",
                "page_number",
                "chunk_index"
            ]

            for field in required_fields:
                if field not in chunk:
                    raise ValueError(
                        f"Missing '{field}' at chunk {index}"
                    )

            paper_title = (
                chunk.get("title") or "Research Paper"
            )

            payload = {
                "paper_id": chunk.get("paper_id"),
                "title": paper_title,

                # Backward compatibility with existing retrievers
                "paper_title": paper_title,

                "authors": chunk.get("authors", []),
                "year": chunk.get("year"),
                "doi": chunk.get("doi"),
                "source": chunk.get("source"),
                "pdf_url": chunk.get("pdf_url"),

                "text": chunk["text"],
                "page_number": chunk["page_number"],
                "chunk_index": chunk["chunk_index"]
            }

            points.append(
                models.PointStruct(
                    id=generate_point_id(chunk),
                    vector=vector,
                    payload=payload
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        uploaded = min(start + len(batch), total_chunks)

        print(
            f"Uploaded {uploaded}/{total_chunks} points"
        )


# --------------------------------------------------
# 6. Verify Qdrant storage
# --------------------------------------------------

def verify_storage(client):
    """Verify point count and inspect stored metadata."""

    collection_info = client.get_collection(COLLECTION_NAME)

    print("\nQdrant Storage Verification")
    print("---------------------------")

    print("Collection:", COLLECTION_NAME)
    print("Stored Points:", collection_info.points_count)
    print("Vector Dimensions:", VECTOR_SIZE)

    records, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=1,
        with_payload=True,
        with_vectors=False
    )

    if records:

        print("\nSample Stored Metadata")
        print("----------------------")

        payload = records[0].payload

        for key, value in payload.items():
            print(f"{key}: {value}")


# --------------------------------------------------
# 7. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    client = None

    try:

        client = get_qdrant_client()

        create_collection(client)

        embedded_chunks = load_embeddings()

        print(
            "\nTotal embeddings loaded:",
            len(embedded_chunks)
        )

        if embedded_chunks:
            print(
                "Paper Title:",
                embedded_chunks[0].get("title")
            )

            print(
                "Paper ID:",
                embedded_chunks[0].get("paper_id")
            )

        store_embeddings(client, embedded_chunks)

        verify_storage(client)

        print("\nMetadata-aware Qdrant Storage Successful!")

    except Exception as error:

        print("\nQdrant Storage Error:", error)

    finally:

        if client is not None:
            client.close()
