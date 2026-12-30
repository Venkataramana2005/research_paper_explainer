from agents import Agent, RunContextWrapper

from app.agents.paper_context import get_paper_context
from app.config.model_config import model_settings
from app.config.models import get_default_model
from app.guardrails import validate_agent_output, validate_user_input
from app.schemas.agent_context import AgentContext
from app.tools import get_analysis_field, get_paper_metadata, search_paper_content


def math_diagram_instructions(
    context: RunContextWrapper[AgentContext],
    agent: Agent[AgentContext],
) -> str:
    return f"""
You are an expert in mathematics, deep learning, and model architectures.
Analyze the provided research paper.

Cover:
1. Important mathematical equations
2. Meaning of every variable
3. Equation derivation step by step
4. Mathematical intuition
5. Model architecture
6. Data flow between components
7. Mermaid architecture diagram

Rules:
- Explain equations step by step.
- Use LaTeX for mathematical expressions.
- Explain every symbol and variable.
- Use only equations supported by the paper context.
- Never invent mathematical formulas; explicitly note if exact equations are omitted from the context.
- Generate valid Mermaid flowchart syntax for diagrams.

{get_paper_context(context)}
""".strip()


math_diagram_agent: Agent[AgentContext] = Agent(
    name="Math Diagram Agent",
    handoff_description=(
        "Explains mathematical equations, derivations, architecture data flow, and Mermaid diagrams."
    ),
    instructions=math_diagram_instructions,
    model=get_default_model(),
    model_settings=model_settings,
    tools=[get_paper_metadata, get_analysis_field, search_paper_content],
    input_guardrails=[validate_user_input],
    output_guardrails=[validate_agent_output],
)
