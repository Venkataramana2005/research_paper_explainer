import json
import logging
import re
from pathlib import Path
from typing import Any

from app.config.settings import STORAGE_DIR
from app.schemas.paper_analysis import PaperAnalysis
from ingestion.pdf_parser import PDFMetadata
from ingestion.paper_processor import ProcessedPaper

logger = logging.getLogger(__name__)

PAPER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class PaperStorageService:
    """Manages per-paper files safely under <base_dir>/<paper_id>/."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir: Path = (
            Path(base_dir) if base_dir is not None else STORAGE_DIR / "papers"
        )

    @staticmethod
    def sanitize_paper_id(raw_name: str) -> str:
        safe_id = re.sub(r"[^a-z0-9_-]+", "_", Path(raw_name).stem.lower()).strip("_")
        if not safe_id:
            raise ValueError("Invalid paper file name.")
        return safe_id

    def get_paper_dir(self, paper_id: str) -> Path:
        if not PAPER_ID_RE.match(paper_id):
            raise ValueError(
                "Invalid paper_id format. Use lowercase letters, numbers, '-' or '_'."
            )
        base_resolved = self.base_dir.resolve()
        candidate = (base_resolved / paper_id).resolve()
        if base_resolved not in candidate.parents:
            raise ValueError("Invalid paper_id path.")
        return candidate

    def save_pdf(self, paper_id: str, content: bytes) -> Path:
        if not content:
            raise ValueError("Uploaded PDF content is empty.")
        paper_dir = self.get_paper_dir(paper_id)
        paper_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = paper_dir / f"{paper_id}.pdf"
        pdf_path.write_bytes(content)
        return pdf_path

    def save_processed_paper(self, paper_id: str, processed: ProcessedPaper) -> Path:
        paper_dir = self.get_paper_dir(paper_id)
        paper_dir.mkdir(parents=True, exist_ok=True)
        out_path = paper_dir / "processed_paper.json"
        out_path.write_text(processed.model_dump_json(indent=4), encoding="utf-8")
        return out_path

    def processed_paper_path(self, paper_id: str) -> Path:
        path = self.get_paper_dir(paper_id) / "processed_paper.json"
        if not path.is_file():
            raise FileNotFoundError(f"Paper '{paper_id}' not found.")
        return path

    def load_processed_paper_dict(self, paper_id: str) -> dict[str, Any]:
        return json.loads(self.processed_paper_path(paper_id).read_text(encoding="utf-8"))

    def save_analysis(self, paper_id: str, analysis: PaperAnalysis) -> Path:
        paper_dir = self.get_paper_dir(paper_id)
        paper_dir.mkdir(parents=True, exist_ok=True)
        out_path = paper_dir / "paper_analysis.json"
        out_path.write_text(analysis.model_dump_json(indent=4), encoding="utf-8")
        return out_path

    def analysis_path(self, paper_id: str) -> Path:
        path = self.get_paper_dir(paper_id) / "paper_analysis.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"Analysis not found for paper '{paper_id}'. Run analysis first."
            )
        return path

    def load_analysis(self, paper_id: str) -> PaperAnalysis | None:
        path = self.get_paper_dir(paper_id) / "paper_analysis.json"
        if not path.is_file():
            return None
        return PaperAnalysis.model_validate_json(path.read_text(encoding="utf-8"))

    def load_paper_name(self, paper_id: str) -> str:
        path = self.get_paper_dir(paper_id) / "processed_paper.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                metadata = data.get("metadata") or {}
                return metadata.get("title") or data.get("file_name") or paper_id
            except Exception:
                logger.warning("Failed to read metadata for paper '%s'", paper_id)
        return paper_id

    def list_papers(self) -> list[dict[str, Any]]:
        if not self.base_dir.exists():
            return []

        items: list[dict[str, Any]] = []
        for entry in sorted(self.base_dir.iterdir()):
            if not entry.is_dir():
                continue
            processed_path = entry / "processed_paper.json"
            analysis_path = entry / "paper_analysis.json"
            file_name: str | None = None
            metadata: PDFMetadata | None = None

            if processed_path.is_file():
                try:
                    data = json.loads(processed_path.read_text(encoding="utf-8"))
                    file_name = data.get("file_name")
                    if data.get("metadata"):
                        metadata = PDFMetadata.model_validate(data["metadata"])
                except Exception:
                    logger.warning(
                        "Failed to parse processed_paper.json for '%s'", entry.name
                    )

            items.append(
                {
                    "paper_id": entry.name,
                    "file_name": file_name,
                    "metadata": metadata,
                    "has_analysis": analysis_path.is_file(),
                }
            )
        return items
