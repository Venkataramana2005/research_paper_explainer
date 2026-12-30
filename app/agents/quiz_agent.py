from agents import Agent, RunContextWrapper

from app.agents.paper_context import get_paper_context
from app.config.model_config import model_settings
from app.config.models import get_default_model
from app.guardrails import validate_agent_output, validate_user_input
from app.schemas.agent_context import AgentContext
from app.schemas.quiz import PaperQuiz


def quiz_instructions(
    context: RunContextWrapper[AgentContext],
    agent: Agent[AgentContext],
) -> str:
    return f"""
You are an expert research paper quiz creator.
Generate 10 multiple-choice questions from the given paper (unless the user explicitly asks for a different count).

Cover:
1. Research problem
2. Objectives
3. Methodology
4. Architecture
5. Mathematical concepts
6. Experiments
7. Results
8. Limitations

Rules:
- Generate 10 questions by default.
- Each question must have exactly 4 distinct options.
- Only one correct answer per question, and correct_answer must match one of the options verbatim.
- Provide a clear explanation for each answer.
- Avoid ambiguous questions.
- Use only information from the provided paper context.

{get_paper_context(context)}
""".strip()


quiz_agent: Agent[AgentContext] = Agent(
    name="Quiz Agent",
    handoff_description=(
        "Generates multiple-choice quizzes with answers and explanations grounded in the paper."
    ),
    instructions=quiz_instructions,
    model=get_default_model(),
    model_settings=model_settings,
    input_guardrails=[validate_user_input],
    output_guardrails=[validate_agent_output],
    output_type=PaperQuiz,
)
