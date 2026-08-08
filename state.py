"""State definition for OrbitDesk Support Agent Network."""

from typing import List, Dict, Any, Optional, TypedDict
from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    source_id: str = Field(..., description="Knowledge-base document ID (e.g., KB-003) or resolved-case ID (e.g., CASE-1041)")
    passage: str = Field(..., description="Relevant excerpt or passage identifier")


class SupportResponseSchema(BaseModel):
    classification: str = Field(
        ...,
        description="Classification category: answerable, requires_clarification, requires_escalation, out_of_scope, safe_failure"
    )
    answer: str = Field(..., description="Suggested response for the user")
    sources: List[SourceReference] = Field(default_factory=list, description="Source references supporting the answer")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")
    requires_human: bool = Field(..., description="Flag indicating if human support intervention is required")
    reason: str = Field(..., description="Brief explanation of the routing and confidence decision")
    clarification_question: Optional[str] = Field(default=None, description="Optional question if clarification is required")
    warnings: List[str] = Field(default_factory=list, description="Warnings or caveats regarding the response")


class AgentState(TypedDict, total=False):
    question_id: Optional[str]
    user_query: str
    classification: str
    retrieved_passages: List[Dict[str, Any]]
    draft_answer: str
    final_response: Dict[str, Any]
    verification_passed: bool
    verification_feedback: str
    retry_count: int
    execution_logs: List[str]
    metrics: Dict[str, float]
