"""
Pydantic v2 request and response schemas for the multi-portal chatbot API.
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator

from app.config import settings


SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{6,64}$"


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Current user question")
    portal_id: Literal["client", "public", "admin"] = Field(
        ..., description="Target portal (strictly isolated)"
    )
    history: list[ChatTurn] = Field(
        default_factory=list,
        description=(
            "Previous conversation turns (last 4-6 turns). Optional when session_id "
            "is sent: the server then uses the saved history of that session."
        ),
    )
    session_id: str | None = Field(
        default=None,
        pattern=SESSION_ID_PATTERN,
        description="Optional chat session id. When set, the turn is saved to that session.",
    )
    replace_turn_id: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Edit mode: id of the saved turn this question replaces. It must be the LAST turn of "
            "session_id. The old turn is only removed once the new answer is ready."
        ),
    )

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

    @model_validator(mode="after")
    def replace_needs_session(self) -> "ChatRequest":
        if self.replace_turn_id is not None and not self.session_id:
            raise ValueError("replace_turn_id requires session_id.")
        return self

    @field_validator("history")
    @classmethod
    def cap_history(cls, turns: list[ChatTurn]) -> list[ChatTurn]:
        max_messages = settings.MAX_HISTORY_TURNS * 2
        if len(turns) > max_messages:
            return turns[-max_messages:]
        return turns


class SourceSection(BaseModel):
    """A section of a cited page, shown as a small sub-link inside the page's source chip."""
    title: str
    url: str


class RetrievedSource(BaseModel):
    document: str
    chunk_index: int
    portal: str
    title: str = ""
    section: str = ""
    url: str = ""  # Clickable Docusaurus URL (e.g., /client/user-guide/home#page-features)
    label: str = ""  # Chip text after grouping by page, e.g. "Pricing (Dashboard) – Feature comparison and tools"
    sections: list[SourceSection] = Field(default_factory=list)  # cited sections, when the chip is a whole page
    snippet: str = ""
    distance: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    retrieved_by: list[str] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list)


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    question: str
    answer: str
    portal_id: str
    sources: list[RetrievedSource] = Field(default_factory=list)
    mode: Literal["rag", "direct", "refusal"]
    usage: TokenUsage = Field(default_factory=TokenUsage)
    session_id: str | None = None
    turn_id: int | None = None  # id of the saved turn; the client sends it back to edit that turn
    attempts_used: int = 1
    model: str = ""
    pii_redacted: list[str] = Field(default_factory=list)


class SessionListItem(BaseModel):
    session_id: str
    title: str
    chat_summary: str = ""
    total_tokens: int = 0
    turn_count: int = 0
    created_at: str = ""
    updated_at: str = ""


class TurnRecord(BaseModel):
    turn_id: int
    question: str
    answer: str
    mode: str
    sources: list[dict] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str = ""
    attempts_used: int = 1
    pii_redacted: list[str] = Field(default_factory=list)
    timestamp: str = ""


class SessionDetail(BaseModel):
    session_id: str
    portal_id: str
    title: str
    chat_summary: str = ""
    total_tokens: int = 0
    created_at: str = ""
    updated_at: str = ""
    summary: str = ""
    summarized_up_to: int = 0
    state: dict = Field(default_factory=dict)
    turns: list[TurnRecord] = Field(default_factory=list)