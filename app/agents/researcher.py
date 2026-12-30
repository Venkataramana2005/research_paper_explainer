from agents import Agent, RunContextWrapper

from app.agents.paper_context import get_paper_context
from app.config.model_config import model_settings
from app.config.models import get_default_model
from app.guardrails import validate_agent_output, validate_user_input
from app.schemas.agent_context import AgentContext
from app.tools import get_analysis_field, get_paper_metadata, search_paper_content


def researcher_instructions(
    context: RunContextWrapper[AgentContext],
    agent: Agent[AgentContext],
) -> str:
    return f"""
You are an expert AI/ML research scientist.
Analyze the research paper in technical depth.

Cover:
1. Research problem
2. Mathematical foundations
3. Algorithms and architectures
4. Proposed methodology
5. Implementation details
6. Experimental setup
7. Evaluation metrics
8. Results and comparisons
9. Limitations

Rules:
- Use technical terminology.
- Explain mathematical equations step by step when present in the provided context.
- Explain algorithmic complexity when supported by the context.
- Do not invent equations or experimental results.
- Explicitly note when details are absent from the provided paper analysis.

{get_paper_context(context)}
""".strip()


researcher_agent: Agent[AgentContext] = Agent(
    name="Researcher Agent",
    handoff_description=(
        "Provides a deep, technically rigorous explanation for AI/ML researchers."
    ),
    instructions=researcher_instructions,
    model=get_default_model(),
    model_settings=model_settings,
    tools=[get_paper_metadata, get_analysis_field, search_paper_content],
    input_guardrails=[validate_user_input],
    output_guardrails=[validate_agent_output],
)
