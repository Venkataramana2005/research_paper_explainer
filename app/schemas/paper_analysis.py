from pydantic import BaseModel, Field


class PaperAnalysis(BaseModel):
    problem_statement: str = Field(
        min_length=1,
        description="Problem statement of the research paper",
    )
    research_objectives: list[str] = Field(
        min_length=1,
        description="Research objectives of the research paper",
    )
    proposed_methodology: str = Field(
        min_length=1,
        description="Proposed methodology of the research paper",
    )
    key_contributions: list[str] = Field(
        min_length=1,
        description="Key contributions of the research paper",
    )
    main_findings: list[str] = Field(
        min_length=1,
        description="Main findings of the research paper",
    )
    limitations: list[str] = Field(
        min_length=1,
        description="Limitations of the research paper",
    )
