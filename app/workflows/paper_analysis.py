import asyncio
from pathlib import Path
from agents import Runner

from app.agents.paper_analyzer import paper_analyzer_agent
from app.agents.paper_context import load_processed_paper_context
from app.config.settings import STORAGE_DIR
from app.schemas.paper_analysis import PaperAnalysis


async def analyze_paper(file_path: str | Path) -> PaperAnalysis:
    context = load_processed_paper_context(file_path)
    result = await Runner.run(
        paper_analyzer_agent,
        "Analyze this research paper and return the structured PaperAnalysis.",
        context=context,
    )
    return result.final_output


if __name__ == "__main__":
    input_path = STORAGE_DIR / "processed_paper.json"
    output_path = STORAGE_DIR / "paper_analysis.json"

    analysis = asyncio.run(analyze_paper(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(analysis.model_dump_json(indent=4), encoding="utf-8")

    print(analysis.model_dump_json(indent=4))
    print(f"\nAnalysis saved: {output_path}")
