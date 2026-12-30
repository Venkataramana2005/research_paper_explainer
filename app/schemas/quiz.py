from pydantic import BaseModel, Field, model_validator


class QuizQuestion(BaseModel):
    question: str = Field(min_length=1)
    options: list[str] = Field(min_length=4, max_length=4)
    correct_answer: str = Field(min_length=1)
    explanation: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_options_and_answer(self) -> "QuizQuestion":
        if len(set(opt.strip() for opt in self.options)) != 4:
            raise ValueError("All 4 quiz options must be unique and non-empty.")
        if any(not opt.strip() for opt in self.options):
            raise ValueError("Quiz options must not be blank.")
        if self.correct_answer not in self.options:
            raise ValueError(
                f"correct_answer {self.correct_answer!r} must match one of the options."
            )
        return self


class PaperQuiz(BaseModel):
    questions: list[QuizQuestion] = Field(min_length=1)
