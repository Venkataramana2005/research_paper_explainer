import json
from pydantic import BaseModel
from agents import RunContextWrapper, function_tool

from app.schemas.agent_context import AgentContext

_VALID_ANALYSIS_FIELDS = (
    "problem_statement",
    "research_objectives",
    "proposed_methodology",
    "key_contributions",
    "main_findings",
    "limitations",
)


def _analysis_dict(ctx: AgentContext) -> dict[str, object]:
    if ctx.paper_analysis is None:
        return {}
    if isinstance(ctx.paper_analysis, BaseModel):
        return ctx.paper_analysis.model_dump()
    return dict(ctx.paper_analysis)


def _paper_metadata_impl(ctx: RunContextWrapper[AgentContext]) -> str:
    paper_ctx = ctx.context
    if paper_ctx is None:
        return "No active paper context is loaded."
    return json.dumps(
        {
            "paper_id": paper_ctx.paper_id,
            "paper_name": paper_ctx.paper_name,
            "has_analysis": paper_ctx.paper_analysis is not None,
            "has_raw_content": bool(paper_ctx.paper_content),
            "available_analysis_fields": list(_analysis_dict(paper_ctx).keys()),
        },
        indent=2,
    )


def _analysis_field_impl(ctx: RunContextWrapper[AgentContext], field_name: str) -> str:
    paper_ctx = ctx.context
    if paper_ctx is None:
        return "No active paper context is loaded."
    analysis = _analysis_dict(paper_ctx)
    if not analysis:
        return "Paper analysis is not available in the current context."

    normalized = field_name.strip().lower().replace(" ", "_")
    if normalized not in analysis:
        return (
            f"Field '{field_name}' not found. "
            f"Available fields: {', '.join(sorted(analysis.keys()) or _VALID_ANALYSIS_FIELDS)}."
        )
    return json.dumps({normalized: analysis[normalized]}, indent=2, ensure_ascii=False)


def _search_paper_impl(
    ctx: RunContextWrapper[AgentContext],
    query: str,
    max_results: int = 5,
) -> str:
    paper_ctx = ctx.context
    if paper_ctx is None:
        return "No active paper context is loaded."

    cleaned_query = query.strip().lower()
    if not cleaned_query:
        return "Search query must not be empty."

    limit = max(1, min(max_results, 10))
    searchable_blocks: list[tuple[str, str]] = []

    if paper_ctx.paper_content:
        for chunk in paper_ctx.paper_content.split("\n\n"):
            text = chunk.strip()
            if text:
                header = text.splitlines()[0][:80]
                searchable_blocks.append((header, text))

    for key, value in _analysis_dict(paper_ctx).items():
        if isinstance(value, list):
            for idx, item in enumerate(value, start=1):
                searchable_blocks.append((f"{key}[{idx}]", str(item)))
        else:
            searchable_blocks.append((key, str(value)))

    terms = [term for term in cleaned_query.split() if len(term) > 1] or [cleaned_query]
    scored: list[tuple[int, str, str]] = []
    for label, text in searchable_blocks:
        lower = text.lower()
        score = sum(lower.count(term) for term in terms)
        if score > 0:
            snippet = text if len(text) <= 500 else f"{text[:500]}..."
            scored.append((score, label, snippet))

    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return f"No matches found for '{query}' in the current paper context."

    return json.dumps(
        [
            {"source": label, "score": score, "snippet": snippet}
            for score, label, snippet in scored[:limit]
        ],
        indent=2,
        ensure_ascii=False,
    )


@function_tool
def get_paper_metadata(ctx: RunContextWrapper[AgentContext]) -> str:
    """Return metadata and available fields for the currently loaded research paper."""
    return _paper_metadata_impl(ctx)


@function_tool
def get_analysis_field(ctx: RunContextWrapper[AgentContext], field_name: str) -> str:
    """Fetch a specific field from the paper analysis (e.g., limitations, main_findings)."""
    return _analysis_field_impl(ctx, field_name)


@function_tool
def search_paper_content(
    ctx: RunContextWrapper[AgentContext],
    query: str,
    max_results: int = 5,
) -> str:
    """Search the active paper's sections and analysis for lines matching a keyword query."""
    return _search_paper_impl(ctx, query, max_results=max_results)
