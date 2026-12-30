import json
from pathlib import Path
from typing import Any
from pydantic import BaseModel
from agents import RunContextWrapper

from app.schemas.agent_context import AgentContext


def _require_context(context: RunContextWrapper[AgentContext]) -> AgentContext:
    if context.context is None:
        raise ValueError(
            "AgentContext is missing. Pass context=AgentContext(...) to Runner.run()."
        )
    return context.context


def _serialize_analysis(analysis: BaseModel | dict[str, Any]) -> str:
    data = analysis.model_dump() if isinstance(analysis, BaseModel) else analysis
    return json.dumps(data, indent=4, ensure_ascii=False)


def get_paper_context(context: RunContextWrapper[AgentContext]) -> str:
    """Format paper analysis context for dynamic agent instructions."""
    ctx = _require_context(context)
    if ctx.paper_analysis is None:
        raise ValueError(
            f"AgentContext for paper '{ctx.paper_id}' is missing paper_analysis."
        )
    return (
        f"Paper ID: {ctx.paper_id}\n"
        f"Paper Name: {ctx.paper_name}\n\n"
        f"Paper Analysis:\n"
        f"{_serialize_analysis(ctx.paper_analysis)}"
    )


def get_raw_paper_context(context: RunContextWrapper[AgentContext]) -> str:
    """Format extracted raw paper section content for the Paper Analyzer agent."""
    ctx = _require_context(context)
    if not ctx.paper_content:
        raise ValueError(
            f"AgentContext for paper '{ctx.paper_id}' is missing paper_content."
        )
    return (
        f"Paper ID: {ctx.paper_id}\n"
        f"Paper Name: {ctx.paper_name}\n\n"
        f"Extracted Paper Sections:\n"
        f"{ctx.paper_content}"
    )


def get_paper_metadata_context(context: RunContextWrapper[AgentContext]) -> str:
    """Format lightweight paper metadata for the Orchestrator agent."""
    ctx = _require_context(context)
    return f"Active Paper ID: {ctx.paper_id}\nActive Paper Name: {ctx.paper_name}"


def load_analysis_context(
    file_path: str | Path,
    paper_id: str | None = None,
    paper_name: str | None = None,
) -> AgentContext:
    """Load a paper analysis JSON file and wrap it in an AgentContext."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Paper analysis file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    resolved_id = paper_id or data.get("id") or path.stem
    resolved_name = paper_name or data.get("file_name") or path.stem
    return AgentContext(
        paper_id=resolved_id,
        paper_name=resolved_name,
        paper_analysis=data,
    )


def load_processed_paper_context(file_path: str | Path) -> AgentContext:
    """Load a processed paper JSON file and wrap its sections in an AgentContext."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Processed paper file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    sections = data.get("sections")
    if not isinstance(sections, list) or not sections:
        raise ValueError(f"Processed paper '{path}' contains no valid 'sections'.")

    paper_content = "\n\n".join(
        f"Section: {section.get('title', 'Untitled')}\n{section.get('content', '')}"
        for section in sections
    )
    metadata = data.get("metadata") or {}
    return AgentContext(
        paper_id=data.get("id") or path.stem,
        paper_name=metadata.get("title") or data.get("file_name") or path.stem,
        paper_content=paper_content,
    )
