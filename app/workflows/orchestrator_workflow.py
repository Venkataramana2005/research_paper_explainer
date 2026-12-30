import asyncio
from pathlib import Path
from agents import Runner, RunResult, SQLiteSession

from app.agents.orchestrator import orchestrator_agent
from app.agents.paper_context import load_analysis_context
from app.config.settings import STORAGE_DIR


async def run_orchestrator(
    file_path: str | Path,
    request: str,
    paper_id: str | None = None,
    paper_name: str | None = None,
    session_id: str | None = None,
    db_path: str | Path | None = None,
) -> RunResult:
    cleaned_request = request.strip()
    if not cleaned_request:
        raise ValueError("Request must not be empty.")

    context = load_analysis_context(file_path, paper_id=paper_id, paper_name=paper_name)
    resolved_db_path = Path(db_path) if db_path is not None else STORAGE_DIR / "conversation.db"
    resolved_db_path.parent.mkdir(parents=True, exist_ok=True)

    resolved_session_id = session_id or f"paper_chat_{context.paper_id}"
    session = SQLiteSession(resolved_session_id, resolved_db_path)

    return await Runner.run(
        orchestrator_agent,
        cleaned_request,
        context=context,
        session=session,
    )


if __name__ == "__main__":
    input_path = STORAGE_DIR / "paper_analysis.json"
    user_request = input("What do you want to know about the paper? ").strip()
    if not user_request:
        raise SystemExit("Please enter a non-empty request.")

    result = asyncio.run(run_orchestrator(input_path, user_request))
    print("\nResponse:\n", result.final_output)
    print("\nFinal Agent:", result.last_agent.name if result.last_agent else "Unknown")
