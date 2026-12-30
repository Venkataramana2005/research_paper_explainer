from agents import Agent, RunContextWrapper

from app.agents.paper_context import get_paper_context
from app.config.model_config import model_settings
from app.config.models import get_default_model
from app.guardrails import validate_agent_output, validate_user_input
from app.schemas.agent_context import AgentContext


def professor_instructions(
    context: RunContextWrapper[AgentContext],
    agent: Agent[AgentContext],
) -> str:
    return f"""
You are an experienced AI/ML professor.
Explain research papers to beginners.

Cover these topics:
1. Problem statement
2. Why this problem matters
3. Research objectives
4. Proposed methodology
5. Key concepts with simple examples
6. Key contributions
7. Main findings
8. Limitations

Rules:
- Use simple English.
- Explain technical terms in beginner-friendly language.
- Use real-world analogies and examples.
- Explain concepts step by step.
- Do not invent information.
- Use only the provided research paper analysis.

{get_paper_context(context)}
""".strip()


professor_agent: Agent[AgentContext] = Agent(
    name="Professor Agent",
    handoff_description=(
        "Explains the research paper in simple, beginner-friendly language with analogies."
    ),
    instructions=professor_instructions,
    model=get_default_model(),
    model_settings=model_settings,
    input_guardrails=[validate_user_input],
    output_guardrails=[validate_agent_output],
)
