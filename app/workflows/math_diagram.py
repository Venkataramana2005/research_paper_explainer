import asyncio
from pathlib import Path
from agents import Runner

from app.agents.math_diagram import math_diagram_agent
from app.agents.paper_context import load_analysis_context
from app.config.settings import STORAGE_DIR


async def explain_math(
    file_path: str | Path,
    paper_id: str | None = None,
    paper_name: str | None = None,
) -> str:
    context = load_analysis_context(file_path, paper_id=paper_id, paper_name=paper_name)
    result = await Runner.run(
        math_diagram_agent,
        "Explain the mathematical concepts, equations, and architecture with a Mermaid diagram.",
        context=context,
    )
    return result.final_output


if __name__ == "__main__":
    input_path = STORAGE_DIR / "paper_analysis.json"
    output_path = STORAGE_DIR / "math_diagram_explanation.md"

    explanation = asyncio.run(explain_math(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(explanation, encoding="utf-8")

    print(explanation)
    print(f"\nExplanation saved: {output_path}")
