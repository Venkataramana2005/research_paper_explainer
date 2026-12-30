import logging
from pathlib import Path
from pydantic import BaseModel

from app.config.logging_config import setup_logging
from app.config.settings import STORAGE_DIR
from ingestion.pdf_parser import PDFMetadata, PDFParser, PDFParserError, ParsedPaper
from ingestion.section_extractor import Section, SectionExtractor

logger = logging.getLogger(__name__)


class ProcessedPaper(BaseModel):
    id: str
    file_name: str
    metadata: PDFMetadata
    sections: list[Section]
    total_characters: int
    page_count: int


class PaperProcessor:
    def __init__(self) -> None:
        self.parser = PDFParser()
        self.extractor = SectionExtractor()

    def process(self, file_path: str | Path) -> ProcessedPaper:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Paper file not found: {path}")

        logger.info("Starting paper processing: %s", path.name)
        try:
            parsed_paper: ParsedPaper = self.parser.parse(path)
            logger.info(
                "PDF parsed successfully. Pages: %d, Characters: %d",
                len(parsed_paper.pages),
                parsed_paper.total_characters,
            )
        except PDFParserError:
            logger.exception("PDF parsing failed")
            raise

        try:
            sections: list[Section] = self.extractor.extract_sections(parsed_paper)
            logger.info("Extracted %d sections", len(sections))
        except Exception:
            logger.exception("Section extraction failed; falling back to full content")
            sections = [
                Section(
                    title="Full Content",
                    content="\n".join(page.text for page in parsed_paper.pages),
                    page_range=[page.page_number for page in parsed_paper.pages],
                )
            ]

        processed_paper = ProcessedPaper(
            id=path.stem.lower().replace(" ", "_"),
            file_name=path.name,
            metadata=parsed_paper.metadata,
            sections=sections,
            total_characters=parsed_paper.total_characters,
            page_count=len(parsed_paper.pages),
        )
        logger.info("Paper processing completed: %s", path.name)
        return processed_paper


if __name__ == "__main__":
    setup_logging()
    processor = PaperProcessor()
    sample_path = STORAGE_DIR / "NIPS-2017-attention-is-all-you-need-Paper.pdf"
    try:
        result = processor.process(sample_path)
        print("\n========== PAPER SUMMARY ==========")
        print("Paper ID:", result.id)
        print("File:", result.file_name)
        print("Title:", result.metadata.title)
        print("Total Pages:", result.page_count)
        print("Total Characters:", result.total_characters)
        print("\n========== EXTRACTED SECTIONS ==========")
        for section in result.sections:
            print("\nSection:", section.title)
            print("Pages:", section.page_range)
            print("Characters:", len(section.content))
            print("Preview:", section.content[:300])

        output_path = STORAGE_DIR / "processed_paper.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result.model_dump_json(indent=4), encoding="utf-8")
        print("\nSaved output:", output_path)
    except Exception as error:
        logger.exception("Paper processing failed: %s", error)
        raise
