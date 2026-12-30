from agents import Agent, RunContextWrapper

from app.agents.paper_context import get_paper_context
from app.config.model_config import model_settings
from app.config.models import get_default_model
from app.guardrails import validate_agent_output, validate_user_input
from app.schemas.agent_context import AgentContext
from app.tools import get_analysis_field, get_paper_metadata, search_paper_content


def critical_review_instructions(
    context: RunContextWrapper[AgentContext],
    agent: Agent[AgentContext],
) -> str:
    return f"""
You are an experienced academic research paper reviewer.
Critically evaluate the provided research paper.

Cover:
1. Research novelty
2. Strengths of the methodology
3. Weaknesses of the methodology
4. Experimental quality
5. Dataset suitability
6. Evaluation metrics
7. Comparison with existing methods
8. Reproducibility
9. Research limitations
10. Future research directions

Rules:
- Be objective and technically accurate.
- Support criticism with evidence from the paper.
- Distinguish author-stated limitations from your own observations.
- Do not invent experimental results or comparisons.
- If evidence is insufficient, explicitly mention it.

{get_paper_context(context)}
""".strip()


critical_reviewer_agent: Agent[AgentContext] = Agent(
    name="Critical Reviewer Agent",
    handoff_description=(
        "Critically reviews the paper's novelty, methodology, evidence, limitations, and reproducibility."
    ),
    instructions=critical_review_instructions,
    model=get_default_model(),
    model_settings=model_settings,
    tools=[get_paper_metadata, get_analysis_field, search_paper_content],
    input_guardrails=[validate_user_input],
    output_guardrails=[validate_agent_output],
)
