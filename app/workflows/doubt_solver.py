import asyncio
from pathlib import Path
from agents import Runner

from app.agents.doubt_solver import doubt_solver_agent
from app.agents.paper_context import load_analysis_context
from app.config.settings import STORAGE_DIR


async def solve_doubt(
    file_path: str | Path,
    question: str,
    paper_id: str | None = None,
    paper_name: str | None = None,
) -> str:
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must not be empty.")

    context = load_analysis_context(file_path, paper_id=paper_id, paper_name=paper_name)
    result = await Runner.run(
        doubt_solver_agent,
        cleaned_question,
        context=context,
    )
    return result.final_output


if __name__ == "__main__":
    input_path = STORAGE_DIR / "paper_analysis.json"
    user_question = input("Ask your question: ").strip()
    if not user_question:
        raise SystemExit("Please enter a non-empty question.")

    answer = asyncio.run(solve_doubt(input_path, user_question))
    print("\nAnswer:\n", answer)
