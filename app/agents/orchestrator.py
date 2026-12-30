from agents import Agent, RunContextWrapper

from app.agents.critical_reviewer import critical_reviewer_agent
from app.agents.doubt_solver import doubt_solver_agent
from app.agents.math_diagram import math_diagram_agent
from app.agents.paper_context import get_paper_metadata_context
from app.agents.professor import professor_agent
from app.agents.quiz_agent import quiz_agent
from app.agents.researcher import researcher_agent
from app.config.model_config import model_settings
from app.config.models import get_default_model
from app.guardrails import validate_agent_output, validate_user_input
from app.schemas.agent_context import AgentContext


def orchestrator_instructions(
    context: RunContextWrapper[AgentContext],
    agent: Agent[AgentContext],
) -> str:
    return f"""
You are the main research paper assistant.
Route every user request to the most appropriate specialist agent.

Routing rules:
- Beginner explanation -> Professor Agent
- Technical explanation -> Researcher Agent
- Mathematical equations and diagrams -> Math Diagram Agent
- Critical paper review -> Critical Reviewer Agent
- User doubts and questions -> Doubt Solver Agent
- Quiz generation -> Quiz Agent

Rules:
- Always select the most relevant specialist.
- Do not answer specialist questions yourself.
- Hand off the user's complete request to the specialist.

{get_paper_metadata_context(context)}
""".strip()


orchestrator_agent: Agent[AgentContext] = Agent(
    name="Research Paper Orchestrator",
    instructions=orchestrator_instructions,
    model=get_default_model(),
    model_settings=model_settings,
    input_guardrails=[validate_user_input],
    output_guardrails=[validate_agent_output],
    handoffs=[
        professor_agent,
        researcher_agent,
        math_diagram_agent,
        critical_reviewer_agent,
        doubt_solver_agent,
        quiz_agent,
    ],
)
