
import re
import unicodedata


def clean_text(text: str) -> str:
    """
    Clean extracted research paper text.
    """

    if not text:
        return ""

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Normalize Windows and Mac line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove unwanted control characters
    text = "".join(
        char for char in text
        if char.isprintable() or char == "\n"
    )

    # Join words split by hyphens at line endings
    text = re.sub(
        r"(?<=[a-zA-Z])-\s*\n\s*(?=[a-z])",
        "",
        text
    )

    # Replace multiple spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Preserve paragraph breaks
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)

    # Replace single line breaks with spaces
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    # Remove unnecessary spaces
    text = re.sub(r" +", " ", text)

    # Clean spaces around paragraph breaks
    text = re.sub(r" *\n\n *", "\n\n", text)

    return text.strip()


if __name__ == "__main__":

    from ingestion.pdf_loader import load_pdf

    pdf_path = input("Enter research paper PDF path: ").strip()
    pdf_path = pdf_path.strip('"')

    try:
        # Extract PDF text
        pdf_data = load_pdf(pdf_path)

        original_text = pdf_data["full_text"]

        # Clean extracted text
        cleaned_text = clean_text(original_text)

        print("\nText Cleaning Successful!")

        print("Original characters:", len(original_text))
        print("Cleaned characters:", len(cleaned_text))

        print("\nCleaned text preview:")
        print(cleaned_text[:1500])

    except Exception as error:
        print("Text Cleaning Error:", error)
