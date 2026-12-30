from pathlib import Path
from langchain_core.documents import Document


def parse_text(file_path):
    file_path = Path(file_path)

    text = file_path.read_text(encoding="utf-8")

    return [
        Document(
            page_content=text,
            metadata={"source": str(file_path)}
        )
    ]