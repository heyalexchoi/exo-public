"""Final answer tool for providing responses to user queries."""

from textwrap import dedent
from typing import Any


def final_answer(answer: Any):
    """
    Provides the final answer to the user's query.

    Args:
        answer: The final answer to the user's query

    Returns:
        The final answer to the user's query
    """
    return answer


def not_final_answer_yet(reason: str):
    """
    Provides escape valve for final answer route. If observations from this run do not yet support a final answer, or critical evidence is missing, use this tool to explain what is missing.

    Args:
        reason: The reason why the final answer is not yet available

    Returns:
        The reason why final answer is not yet definite.
    """
    return reason

final_answer.short_description = "A function to provide the final answer to the user's query."
