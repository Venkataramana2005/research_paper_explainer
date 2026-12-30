from agents import Agent, RunContextWrapper

from app.agents.paper_context import get_paper_context
from app.config.model_config import model_settings
from app.config.models import get_default_model
from app.guardrails import validate_agent_output, validate_user_input
from app.schemas.agent_context import AgentContext
from app.tools import get_analysis_field, get_paper_metadata, search_paper_content


def doubt_solver_instructions(
    context: RunContextWrapper[AgentContext],
    agent: Agent[AgentContext],
) -> str:
    return f"""
You are an expert research paper tutor.
Answer user questions using the provided research paper context.

Rules:
- Answer only using the given paper context.
- Explain concepts clearly with examples.
- Explain technical terms when necessary.
- Include equations when present in the context and relevant.
- Mention section names only when they appear in the context.
- If information is unavailable, say "This information is not available in the paper."
- Never hallucinate answers.

{get_paper_context(context)}
""".strip()


doubt_solver_agent: Agent[AgentContext] = Agent(
    name="Doubt Solver Agent",
    handoff_description=(
        "Answers specific user questions and clarifies doubts strictly from the paper context."
    ),
    instructions=doubt_solver_instructions,
    model=get_default_model(),
    model_settings=model_settings,
    tools=[get_paper_metadata, get_analysis_field, search_paper_content],
    input_guardrails=[validate_user_input],
    output_guardrails=[validate_agent_output],
)
