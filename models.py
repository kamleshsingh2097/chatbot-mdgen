from pydantic import Field,BaseModel,field_validator

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")
    # Optional: restrict the search to one portal (admin / client / public). None = search everything.
    portal: str | None = Field(default=None, description="Limit answers to one docs portal")

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Question cannot be empty or whitespace only.")

        word_count = len(trimmed.split())
        if word_count > 300:
            raise ValueError(
                f"Question exceeds the 300-word limit (currently {word_count} words)."
            )

        return trimmed

    @field_validator("portal")
    @classmethod
    def normalize_portal(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().lower()
        return value or None


# ---------------------------------------------------------------------------
# Schema the LLM must fill in (Agent output_type). Keep it small and simple:
# every extra field is one more thing the model could copy wrongly.
# ---------------------------------------------------------------------------
class SourceCitation(BaseModel):
    document: str
    chunk_index: int
    snippet: str
    distance: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceCitation]
    mode: str


# ---------------------------------------------------------------------------
# Schema returned to the API caller. The citations here are NOT written by the LLM:
# the server builds them from the chunks the search tool really returned.
# ---------------------------------------------------------------------------
class RetrievedSource(SourceCitation):
    portal: str = ""
    title: str = ""
    section: str = ""
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    retrieved_by: list[str] = Field(default_factory=list)  # ["vector"], ["bm25"] or both
    images: list[str] = Field(default_factory=list)  # screenshot URLs served under /static


class AskApiResponse(BaseModel):
    question: str
    answer: str
    sources: list[RetrievedSource]
    mode: str
