import dspy
from typing import List, Optional


class BaseDescribeSignature(dspy.Signature):
    """
    DSPy Signature for the agent's describe step.
    Uses the same inputs as ReflectionStepSignature but outputs a description
    of the provided media based on agent context and understanding.
    
    The 'instructions' for the LLM call will be provided separately when using this signature
    via the dspy.ChainOfThought(..., instructions=...).

    Inputs:
        query: str, The query or task the agent is trying to accomplish.
        context: str, Any additional context for the query.
        previous_observation_summary: Optional[str], The previous reflection's observation summary.
        procedural_memory: List[str], Accumulated learnings of how to perform actions more successfully.
        previous_facts: Optional[List[str]], The previous reflection's facts list.
        previous_constraints: Optional[List[str]], The previous reflection's constraints list.
        previous_open_questions: Optional[List[str]], The previous reflection's open questions list.
        previous_assumptions: Optional[List[str]], The previous reflection's assumptions list.
        previous_working_plan: Optional[str], The previous step's working plan.
        previous_action_description: Optional[str], The previous step's selected action.
        previous_action_justification: Optional[str], The previous step's action justification.
        

    Outputs:
        description: str, Detailed description of the provided media, incorporating agent context and understanding.
    """
    # QUERY INPUTS:
    query: str = dspy.InputField(
        desc="The top level query."
    )
    context: str = dspy.InputField(
        desc="Any additional context for the query."
    )
    # PREVIOUS REFLECTION:
    previous_observation_summary: Optional[str] = dspy.InputField(
        desc="The previous reflection's observation summary."
    )
    procedural_memory: List[str] = dspy.InputField(
        desc="Accumulated learnings of how to perform actions more successfully."
    )
    previous_facts: Optional[List[str]] = dspy.InputField(
        desc="The previous reflection's facts list."
    )
    previous_constraints: Optional[List[str]] = dspy.InputField(
        desc="The previous reflection's constraints list."
    )
    previous_open_questions: Optional[List[str]] = dspy.InputField(
        desc="The previous reflection's open questions list."
    )
    previous_assumptions: Optional[List[str]] = dspy.InputField(
        desc="The previous reflection's assumptions list."
    )
    # PREVIOUS ACTION:
    previous_working_plan: Optional[str] = dspy.InputField(
        desc="The previous step's working plan."
    )
    previous_action_description: Optional[str] = dspy.InputField(
        desc="The previous step's selected action."
    )
    previous_action_justification: Optional[str] = dspy.InputField(
        desc="The previous step's action justification."
    )
    # OUTPUT:
    description: str = dspy.OutputField(
        desc="Detailed description of the provided media, incorporating agent context and understanding of the task."
    )

    @classmethod
    def from_inputs_and_prediction(cls, inputs: dict, prediction: dspy.Prediction) -> 'BaseDescribeSignature':
        """Create BaseDescribeSignature from dspy.Prediction."""
        return cls(**inputs, **prediction.toDict())


class DescribeImageSignature(BaseDescribeSignature):
    """Signature for describing images with image media input."""
    
    image: dspy.Image = dspy.InputField(
        desc="The image to be described."
    )


class DescribeAudioSignature(BaseDescribeSignature):
    """Signature for describing audio files with audio media input."""
    
    audio: dspy.Audio = dspy.InputField(
        desc="The audio file to be described."
    )


class DescribePDFSignature(BaseDescribeSignature):
    """Signature for describing PDF files with PDF media input."""
    
    pdf: dspy.Image = dspy.InputField(  # Using dspy.Image as requested for PDF input
        desc="The PDF file to be described."
    )