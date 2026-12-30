from pathlib import Path
from pypdf import PdfReader


def parse_pdf(file_path):
    file_path = Path(file_path)
    reader = PdfReader(str(file_path))

    pages = []

    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        pages.append({
            "page_number": page_number + 1,
            "text": text.strip()
        })

    return pages