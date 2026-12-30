import asyncio
from pathlib import Path
from agents import Runner

from app.agents.critical_reviewer import critical_reviewer_agent
from app.agents.paper_context import load_analysis_context
from app.config.settings import STORAGE_DIR


async def review_paper(
    file_path: str | Path,
    paper_id: str | None = None,
    paper_name: str | None = None,
) -> str:
    context = load_analysis_context(file_path, paper_id=paper_id, paper_name=paper_name)
    result = await Runner.run(
        critical_reviewer_agent,
        "Critically review this research paper based on the provided context.",
        context=context,
    )
    return result.final_output


if __name__ == "__main__":
    input_path = STORAGE_DIR / "paper_analysis.json"
    output_path = STORAGE_DIR / "critical_review.md"

    review = asyncio.run(review_paper(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(review, encoding="utf-8")

    print(review)
    print(f"\nReview saved: {output_path}")
