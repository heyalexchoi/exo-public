"""Data models for the supervisor flow."""
from pydantic import BaseModel as PydanticBaseModel, Field, Json, field_validator, model_validator, field_serializer
from typing import Dict, List, Optional, TypedDict, Callable, Annotated, Any, Sequence, Union, Self, TypeAlias, Literal
from langchain_core.messages import AnyMessage # https://langchain-ai.github.io/langgraph/how-tos/state-model/#working-with-message-models
import json
from operator import add
from textwrap import dedent
from langgraph.managed.is_last_step import RemainingSteps
from enum import Enum


class RouteEnum(str, Enum):
    """Available routes for the agent."""
    # WEB_SEARCH = "web_search"
    WIKIPEDIA = "wikipedia" 
    ARXIV = "arxiv"
    CODE = "code"
    BROWSER_USE = "browser_use"
    # THINKING = "thinking"
    MISC = "misc"
    

class ToolCall(PydanticBaseModel):
    """
    OpenAI-style tool call representation used by action modules and the tool executor.

    Attributes:
        name: The registered tool name to invoke.
        arguments: JSON-serializable dict of arguments for the tool.
        description: Optional description of the tool.
    """
    name: str = Field(min_length=1, description="tool name")
    arguments: Dict[str, Any] = Field(default_factory=dict, description="tool arguments")
    # description: Optional[str] = Field(default=None, description="tool description")
    def to_openai_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "arguments": self.arguments}

    @classmethod
    def from_openai_dict(cls, data: Dict[str, Any]) -> 'ToolCall':
        name = data.get("name")
        if not name:
            raise ValueError("Tool call name is required")
        return cls(name=name, arguments=data.get("arguments", {}), 
        # description=data.get("description")
        )


class FinalAnswerReviewResult(PydanticBaseModel):
    """
    Result of the final answer review.
    """
    approved: bool = Field(
        description="Whether the answer is approved"
    )
    explanation: str = Field(
        description="Detailed explanation of the review decision"
    )

class HistoryItem(PydanticBaseModel):
    """Structured record of a single step in the agent's process.

    Attributes:
        observation_summary: str: Summary of the latest observation.
        selected_route: str: Route selected by the router.
        route_rationale: str: Rationale for the selected route.
        action_description: str: Description of the next action.
        action_justification: str: Justification for the next action.
    """

    observation_summary: str
    working_plan: str
    selected_route: str
    route_rationale: str
    action_description: str
    action_justification: str


class BaseModel(PydanticBaseModel):
    """Base model for all models."""
    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        setattr(self, key, value)

    def get(self, key, default=None):
        return getattr(self, key, default)



def update_dict_reducer(
        existing: Dict[Union[str, int], Any], 
        update: Dict[Union[str, int], Any]) -> Dict[Union[str, int], Any]:
    """Update react_agents_state"""

    merged = {
        **existing,
        **update,
    }

    # remove items with None values
    merged = {k: v for k, v in merged.items() if v is not None}

    return merged

