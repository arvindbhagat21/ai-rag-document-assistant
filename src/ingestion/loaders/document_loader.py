from pathlib import Path
from pypdf import PdfReader
from docx import Document as DocxDocument
from langchain_core.documents import Document


def load_document(file_path):
    file_path = Path(file_path)
    extension = file_path.suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(str(file_path))
        documents = []

        for page_number, page in enumerate(reader.pages):
            text = page.extract_text() or ""

            if text.strip():
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(file_path),
                            "page": page_number + 1
                        }
                    )
                )

        return documents

    elif extension == ".txt":
        text = file_path.read_text(encoding="utf-8")

        return [
            Document(
                page_content=text,
                metadata={"source": str(file_path)}
            )
        ]

    elif extension == ".docx":
        doc = DocxDocument(str(file_path))
        text = "\n".join(
            paragraph.text for paragraph in doc.paragraphs
        )

        return [
            Document(
                page_content=text,
                metadata={"source": str(file_path)}
            )
        ]

    else:
        raise ValueError(f"Unsupported file format: {extension}")