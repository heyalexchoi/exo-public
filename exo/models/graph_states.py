"""Langgraph state models"""
from pydantic import Field
from typing import List, Optional, Annotated, Any
from pydantic import JsonValue
from operator import add
from exo.models.base import BaseModel
from exo.models.base import ToolCall
from exo.models.signatures import (
    ReflectionStepSignature,
    FinalAnswerReviewStepSignature,
    DomainRouteSignature,
    ActionSignature,
)
from langgraph.managed.is_last_step import RemainingSteps


class ReActAgentState(BaseModel):
    """State for the ReAct agent."""
    
    final_answer: Optional[JsonValue] = None
    proposed_final_answer: Optional[Any] = None
    error: Optional[str] = None
    remaining_steps: RemainingSteps = 0

    procedural_memory: Annotated[List[str], add] = Field(default_factory=list)

    reflections_history: Annotated[List[ReflectionStepSignature], add] = Field(default_factory=list)
    router_history: Annotated[List[DomainRouteSignature], add] = Field(default_factory=list)
    actions_history: Annotated[List[ActionSignature], add] = Field(default_factory=list)  # Consolidated action (planning + tool call)
    tool_calls_history: Annotated[List[ToolCall], add] = Field(default_factory=list)
    observations_history: Annotated[List[str], add] = Field(default_factory=list)
    
    final_answer_reviews_history: Annotated[List[FinalAnswerReviewStepSignature], add] = Field(default_factory=list)

