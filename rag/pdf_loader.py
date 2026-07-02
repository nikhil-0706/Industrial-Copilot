import fitz
import re
import os


def clean_text(text: str) -> str:
    """
    Cleans extracted PDF text.
    """

    # Fix words split across lines
    text = re.sub(r"-\s*\n\s*", "", text)

    # Replace newlines with spaces
    text = text.replace("\n", " ")

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def load_pdf(pdf_path):

    if not os.path.exists(pdf_path):

        raise FileNotFoundError(
            f"PDF not found:\n{pdf_path}"
        )

    document = fitz.open(pdf_path)

    pages = []

    source = os.path.basename(pdf_path)

    print()

    print("Reading PDF...")

    for page_number in range(len(document)):

        page = document.load_page(page_number)

        text = clean_text(
            page.get_text()
        )

        pages.append({

            "page": page_number + 1,

            "source": source,

            "text": text

        })

    document.close()

    print(f"Pages Loaded : {len(pages)}")

    return pages