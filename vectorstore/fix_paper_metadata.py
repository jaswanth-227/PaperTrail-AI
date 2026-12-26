
import hashlib

from vectorstore.database import get_qdrant_client, COLLECTION_NAME

PAPER_TITLE = (
    "CoANet: Connectivity Attention Network "
    "for Road Extraction from Satellite Imagery"
)

BATCH_SIZE = 50


def generate_paper_id(title: str) -> str:
    return hashlib.sha256(
        title.strip().lower().encode("utf-8")
    ).hexdigest()[:16]


def fix_paper_metadata():
    client = get_qdrant_client()

    try:
        paper_id = generate_paper_id(PAPER_TITLE)

        matching_ids = []
        offset = None

        # Find all existing CoANet points.
        while True:
            points, next_offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            for point in points:
                payload = point.payload or {}

                existing_title = (
                    payload.get("paper_title")
                    or payload.get("title")
                )

                if existing_title == PAPER_TITLE:
                    matching_ids.append(point.id)

            if next_offset is None:
                break

            offset = next_offset

        print("Matching CoANet points:", len(matching_ids))

        if not matching_ids:
            print("No matching points found. Nothing updated.")
            return

        # Update metadata in batches.
        for start in range(0, len(matching_ids), BATCH_SIZE):
            batch_ids = matching_ids[start:start + BATCH_SIZE]

            client.set_payload(
                collection_name=COLLECTION_NAME,
                payload={
                    "paper_id": paper_id,
                    "title": PAPER_TITLE,
                    "paper_title": PAPER_TITLE
                },
                points=batch_ids,
                wait=True
            )

            print(
                f"Updated {min(start + BATCH_SIZE, len(matching_ids))}"
                f"/{len(matching_ids)} points"
            )

        print("\nMETADATA UPDATE COMPLETED")
        print("Paper ID:", paper_id)
        print("Updated points:", len(matching_ids))

    finally:
        client.close()


if __name__ == "__main__":
    fix_paper_metadata()
