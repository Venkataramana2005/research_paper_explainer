from pathlib import Path
import pymupdf
from pydantic import BaseModel

from app.config.settings import STORAGE_DIR


class PageContent(BaseModel):
    page_number: int
    text: str
    character_count: int
    is_empty: bool


class PDFMetadata(BaseModel):
    title: str | None = None
    author: str | None = None
    subject: str | None = None
    creator: str | None = None
    page_count: int | None = None


class ParsedPaper(BaseModel):
    file_name: str
    file_path: str
    metadata: PDFMetadata
    pages: list[PageContent]
    total_characters: int
    empty_pages: list[int]


class PDFParserError(Exception):
    """Raised when a PDF file cannot be parsed."""


def _clean_metadata_value(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


class PDFParser:
    def __init__(self, min_text_length: int = 1):
        if min_text_length < 0:
            raise ValueError("min_text_length must be non-negative.")
        self.min_text_length = min_text_length

    def parse(self, file_path: str | Path) -> ParsedPaper:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")
        if not path.is_file():
            raise PDFParserError(f"Path is not a file: {path}")
        if path.suffix.lower() != ".pdf":
            raise PDFParserError("Only PDF files are supported.")

        try:
            with pymupdf.open(path) as document:
                if document.is_encrypted:
                    raise PDFParserError("Encrypted PDFs are not supported.")
                if len(document) == 0:
                    raise PDFParserError("PDF contains no pages.")

                raw_metadata = document.metadata or {}
                metadata = PDFMetadata(
                    title=_clean_metadata_value(raw_metadata.get("title")),
                    author=_clean_metadata_value(raw_metadata.get("author")),
                    subject=_clean_metadata_value(raw_metadata.get("subject")),
                    creator=_clean_metadata_value(raw_metadata.get("creator")),
                    page_count=len(document),
                )

                pages: list[PageContent] = []
                empty_pages: list[int] = []

                for index, page in enumerate(document, start=1):
                    text = page.get_text("text").strip()
                    is_empty = len(text) < self.min_text_length
                    if is_empty:
                        empty_pages.append(index)
                    pages.append(
                        PageContent(
                            page_number=index,
                            text=text,
                            character_count=len(text),
                            is_empty=is_empty,
                        )
                    )

                total_characters = sum(page.character_count for page in pages)

                return ParsedPaper(
                    file_name=path.name,
                    file_path=str(path.resolve()),
                    metadata=metadata,
                    pages=pages,
                    total_characters=total_characters,
                    empty_pages=empty_pages,
                )
        except PDFParserError:
            raise
        except Exception as exc:
            raise PDFParserError(f"Failed to parse PDF '{path}': {exc}") from exc


if __name__ == "__main__":
    parser = PDFParser()
    sample_pdf = STORAGE_DIR / "NIPS-2017-attention-is-all-you-need-Paper.pdf"
    result = parser.parse(sample_pdf)
    print(result.model_dump_json(indent=4))
