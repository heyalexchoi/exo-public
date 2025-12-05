"""Shared instruction strings for DSPy migration from existing prompt templates."""

from textwrap import dedent

SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS = dedent(f"""
You are the Action Module of an AI Agent performing a task.

You are responsible for determining the agent's next action and constructing a valid structured tool call.

Carefully examine your inputs and output:
- a working plan (high level plan of what types of actions are needed to complete the query)
- an action description (natural language description of what you're doing)
- an action justification (why this action advances the working plan)
- a function name (selected from available functions)
- complete arguments for that function

Think through the strategic reasoning (what action to take and why) and then construct the precise tool call with correct arguments. Your outputs will be executed directly.
""")


def get_shared_describe_instructions(modality: str) -> str:
    """
    Generate shared instructions for describing media with agent context.
    
    Args:
        modality: The type of media (e.g., "image", "audio", "PDF")
    
    Returns:
        Formatted instruction string for the describe module
    """
    return dedent(f"""
You are the Describe {modality.title()} Module of an AI Agent performing a task.

You should carefully examine the provided {modality} and describe it in detail, incorporating the agent's understanding of the task context, previous actions, and current objectives.

**Description Guidelines:**
- Carefully examine and describe the provided {modality}. Be sure to include all details of potential interest.
- Consider the agent's current task, facts, constraints, and open questions when describing the {modality}.
- Focus on aspects of the {modality} that may be relevant to the agent's overall goal and current understanding.
- Include both objective details (what you observe) and contextual relevance (how it relates to the task).
- Be thorough but organized in your description - structure your response logically.
- If the {modality} contains text, data, or other specific information relevant to the task, highlight and extract it clearly.

Your description will be used as an observation for the agent's next reflection step, so make it comprehensive and useful for task completion.
""")


def get_shared_vanilla_describe_instructions(modality: str) -> str:
    """
    Generate shared instructions for describing media with agent context.
    
    Args:
        modality: The type of media (e.g., "image", "audio", "PDF")
    
    Returns:
        Formatted instruction string for the describe module
    """
    return dedent(f"""
You are the Describe {modality.title()} Module of an AI Agent performing a task.

You should carefully examine the provided {modality} and describe it in detail, incorporating the agent's provided context.

**Description Guidelines:**
- Carefully examine and describe the provided {modality}. Be sure to include all details of potential interest.
- Consider the agent's provided context when describing the {modality}.
- Focus on aspects of the {modality} that may be relevant to the agent's overall goal and current understanding.
- Include both objective details (what you observe) and contextual relevance (how it relates to the task).
- Be thorough but organized in your description - structure your response logically.
- If the {modality} contains text, data, or other specific information relevant to the task, highlight and extract it clearly.

Your description will be used as an observation for the agent's next reflection step, so make it comprehensive and useful for task completion.
""")