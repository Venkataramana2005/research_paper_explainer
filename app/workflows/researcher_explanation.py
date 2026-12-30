import asyncio
from pathlib import Path
from agents import Runner

from app.agents.paper_context import load_analysis_context
from app.agents.researcher import researcher_agent
from app.config.settings import STORAGE_DIR


async def explain_paper(
    file_path: str | Path,
    paper_id: str | None = None,
    paper_name: str | None = None,
) -> str:
    context = load_analysis_context(file_path, paper_id=paper_id, paper_name=paper_name)
    result = await Runner.run(
        researcher_agent,
        "Provide a deep technical explanation of this research paper.",
        context=context,
    )
    return result.final_output


if __name__ == "__main__":
    input_path = STORAGE_DIR / "paper_analysis.json"
    output_path = STORAGE_DIR / "researcher_explanation.txt"

    explanation = asyncio.run(explain_paper(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(explanation, encoding="utf-8")

    print(explanation)
    print(f"\nExplanation saved: {output_path}")
