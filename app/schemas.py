"""Request and response shapes, exactly as API_CONTRACT.md describes them.

The descriptions and examples show up in Swagger UI at /docs.
"""

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=1000,
        description="The employee's question, 1-1000 characters.",
        examples=["How much paternity leave do I get?"],
    )

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        # "   " passes min_length but is still an empty question.
        if not value.strip():
            raise ValueError("question must not be empty")
        return value  # returned unchanged: the response echoes it exactly


class CitationOut(BaseModel):
    doc_id: str = Field(description="Policy file name without .md", examples=["08_parental_leave_policy"])
    section: str = Field(description="Top-level section number", examples=["2"])
    quote: str = Field(description="Text copied word for word from the policy")


class AskResponse(BaseModel):
    question: str = Field(description="The question exactly as received")
    answered: bool = Field(description="True if the answer comes from the documents")
    answer: str = Field(description="The answer, or a short statement that the documents don't cover it")
    citations: list[CitationOut] = Field(description="At least one when answered; empty when not")


class HealthResponse(BaseModel):
    status: str = "ok"


class ErrorResponse(BaseModel):
    error: str
