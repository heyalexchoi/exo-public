from typing import Any, Callable, cast, TypedDict, Optional
import pydantic
from exo.gepa.utils.traces import CondensedTraceOutputItem

DspyFullTraceInstructionAdapterReflectiveDataItem = TypedDict('DspyFullTraceInstructionAdapterReflectiveDataItem', {
    'Inputs': dict[str, Any],
    'Generated Outputs': dict[str, Any],
    'Feedback': str,
})


class TaskInputs(pydantic.BaseModel):
    question: str
    context: str

class TaskOutputs(pydantic.BaseModel):
    answer: Optional[str]
    error: Optional[str]

class TaskTrace(pydantic.BaseModel):
    inputs: TaskInputs
    outputs: TaskOutputs
    feedback: str
    human_steps: str
    trace: list[CondensedTraceOutputItem]

class FullTraceReflectionOutput(pydantic.BaseModel):
    predictor_name: str
    estimated_impact: float
    feedback: str
