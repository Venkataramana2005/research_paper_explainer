from typing import Any
from pydantic import BaseModel, Field
from app.schemas.paper_analysis import PaperAnalysis


class AgentContext(BaseModel):
    paper_id: str = Field(min_length=1, description="Unique identifier for the paper")
    paper_name: str = Field(min_length=1, description="Display name or file name of the paper")
    paper_analysis: PaperAnalysis | dict[str, Any] | None = Field(
        default=None,
        description="Structured paper analysis produced by the Paper Analyzer agent",
    )
    paper_content: str | None = Field(
        default=None,
        description="Raw extracted text sections for analysis before PaperAnalysis exists",
    )
