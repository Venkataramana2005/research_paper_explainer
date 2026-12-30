import asyncio
from pathlib import Path
from agents import Runner

from app.agents.paper_context import load_analysis_context
from app.agents.quiz_agent import quiz_agent
from app.config.settings import STORAGE_DIR
from app.schemas.quiz import PaperQuiz


async def generate_quiz(
    file_path: str | Path,
    paper_id: str | None = None,
    paper_name: str | None = None,
) -> PaperQuiz:
    context = load_analysis_context(file_path, paper_id=paper_id, paper_name=paper_name)
    result = await Runner.run(
        quiz_agent,
        "Generate a multiple-choice quiz from this research paper.",
        context=context,
    )
    return result.final_output


if __name__ == "__main__":
    input_path = STORAGE_DIR / "paper_analysis.json"
    output_path = STORAGE_DIR / "paper_quiz.json"

    quiz = asyncio.run(generate_quiz(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(quiz.model_dump_json(indent=4), encoding="utf-8")

    print(quiz.model_dump_json(indent=4))
    print(f"\nQuiz saved: {output_path}")
