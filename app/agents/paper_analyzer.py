from agents import Agent, RunContextWrapper

from app.agents.paper_context import get_raw_paper_context
from app.config.model_config import model_settings
from app.config.models import get_default_model
from app.guardrails import validate_agent_output, validate_user_input
from app.schemas.agent_context import AgentContext
from app.schemas.paper_analysis import PaperAnalysis


def paper_analyzer_instructions(
    context: RunContextWrapper[AgentContext],
    agent: Agent[AgentContext],
) -> str:
    return f"""
You are an expert research paper analyst.
Analyze the provided research paper sections and extract:

1. Problem statement
2. Research objectives
3. Proposed methodology
4. Key contributions
5. Main findings
6. Limitations

Rules:
- Use only information from the research paper.
- Do not hallucinate or invent information.
- If information is unavailable, mention "Not explicitly mentioned in the paper".
- Provide technically accurate explanations.

{get_raw_paper_context(context)}
""".strip()


paper_analyzer_agent: Agent[AgentContext] = Agent(
    name="Paper Analyzer",
    instructions=paper_analyzer_instructions,
    model=get_default_model(),
    model_settings=model_settings,
    input_guardrails=[validate_user_input],
    output_guardrails=[validate_agent_output],
    output_type=PaperAnalysis,
)


if __name__ == "__main__":
    print(paper_analyzer_agent)
