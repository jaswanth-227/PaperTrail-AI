
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768
BATCH_SIZE = 20


# --------------------------------------------------
# 1. Generate embedding for a single document
# --------------------------------------------------

def generate_embedding(
    text: str,
    title: str = "Research Paper"
) -> list:

    if not text or not text.strip():
        raise ValueError("Input text cannot be empty")

    response = client.models.embed_content(
        model=MODEL_NAME,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            title=title,
            output_dimensionality=EMBEDDING_DIMENSIONS
        )
    )

    if not response.embeddings:
        raise ValueError("No embedding returned by Gemini")

    return response.embeddings[0].values


# --------------------------------------------------
# 2. Generate embedding for a user search query
# --------------------------------------------------

def generate_query_embedding(text: str) -> list:
    """Generate an embedding optimized for search queries."""

    if not text or not text.strip():
        raise ValueError("Query cannot be empty")

    response = client.models.embed_content(
        model=MODEL_NAME,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBEDDING_DIMENSIONS
        )
    )

    if not response.embeddings:
        raise ValueError("No query embedding returned")

    return response.embeddings[0].values


# --------------------------------------------------
# 3. Generate embeddings for multiple chunks
# --------------------------------------------------

def generate_embeddings(
    chunks: list,
    title: str = "Research Paper",
    batch_size: int = BATCH_SIZE
) -> list:
    """
    Generate Gemini embeddings while preserving
    all paper and chunk metadata.
    """

    if not chunks:
        return []

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    embedded_chunks = []

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        texts = [chunk["text"] for chunk in batch]

        # Use the actual paper title when available.
        batch_title = batch[0].get("title") or title

        response = client.models.embed_content(
            model=MODEL_NAME,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                title=batch_title,
                output_dimensionality=EMBEDDING_DIMENSIONS
            )
        )

        if not response.embeddings:
            raise ValueError("No embeddings returned by Gemini")

        if len(response.embeddings) != len(batch):
            raise ValueError(
                "Embedding count does not match chunk count"
            )

        for chunk, embedding in zip(batch, response.embeddings):

            # Preserve all metadata from the original chunk.
            embedded_chunk = {
                "paper_id": chunk.get("paper_id"),
                "title": chunk.get("title") or title,
                "authors": chunk.get("authors", []),
                "year": chunk.get("year"),
                "doi": chunk.get("doi"),
                "source": chunk.get("source"),
                "pdf_url": chunk.get("pdf_url"),
                "text": chunk["text"],
                "page_number": chunk["page_number"],
                "chunk_index": chunk["chunk_index"],
                "embedding": embedding.values
            }

            embedded_chunks.append(embedded_chunk)

        print(
            f"Processed {len(embedded_chunks)}/{len(chunks)} chunks"
        )

    return embedded_chunks


# --------------------------------------------------
# 4. Save embeddings as JSON
# --------------------------------------------------

def save_embeddings(
    embedded_chunks: list,
    output_path: str
):

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(embedded_chunks, file)

    print(f"\nEmbeddings saved to: {output_file}")


# --------------------------------------------------
# 5. Main execution: Metadata-aware batch embedding
# --------------------------------------------------

if __name__ == "__main__":

    from ingestion.pdf_loader import load_pdf
    from ingestion.text_cleaner import clean_text
    from ingestion.chunking import chunk_paper

    pdf_path = input(
        "Enter research paper PDF path: "
    ).strip().strip('"')

    try:

        # Load PDF
        pdf_data = load_pdf(pdf_path)

        # Temporary metadata for standalone testing.
        # Later, this will come directly from unified search.
        paper_metadata = {
            "title": (
                "Fully Convolutional Network for Automatic "
                "Road Extraction from Satellite Imagery"
            ),
            "authors": [
                "Alexander V. Buslaev",
                "Selim S. Seferbekov",
                "Vladimir I. Iglovikov",
                "Alexey A. Shvets"
            ],
            "year": 2018,
            "doi": "10.1109/CVPRW.2018.00035",
            "source": "arXiv",
            "pdf_url": "https://arxiv.org/pdf/1806.05182"
        }

        # Clean pages
        cleaned_pages = []

        for page in pdf_data["pages"]:

            cleaned_pages.append({
                "page_number": page["page_number"],
                "text": clean_text(page["text"])
            })

        # Generate metadata-aware chunks
        chunks = chunk_paper(
            cleaned_pages,
            paper_metadata,
            chunk_size=1000,
            chunk_overlap=200
        )

        print("\nTotal chunks:", len(chunks))

        # Generate document embeddings
        embedded_chunks = generate_embeddings(
            chunks,
            title=paper_metadata["title"]
        )

        # Save embeddings
        save_embeddings(
            embedded_chunks,
            "data/processed/embedded_chunks.json"
        )

        print("\nMetadata-aware Batch Embedding Successful!")
        print("Total embedded chunks:", len(embedded_chunks))

        if embedded_chunks:

            first_chunk = embedded_chunks[0]

            print(
                "Embedding dimensions:",
                len(first_chunk["embedding"])
            )

            print("\nFirst Chunk Metadata:")

            for key, value in first_chunk.items():

                if key not in ["text", "embedding"]:
                    print(f"{key}: {value}")

            print("\nFirst Chunk Text:")
            print(first_chunk["text"][:300])

            print(
                "\nFirst 5 vector values:",
                first_chunk["embedding"][:5]
            )

    except Exception as error:
        print("\nBatch Embedding Error:", error)
