import dspy
from typing import Any
from .base import BaseModule

class FormatFinalAnswerSignature(dspy.Signature):
    """
    You are the Final Answer Formatter. Your job is to clean and format answer terms.

    IMPORTANT: Follow any specific formatting instructions in the question. Otherwise, apply these rules:

    1. Numbers:
    - Remove: commas, $, %, units (km, m², Angstroms, etc.)
    - Output only digits and decimal point
    - Even if question says "report in [unit]", remove the unit text

    2. Strings:
    - Expand abbreviations: "St." → "Saint", "Ave." → "Avenue", "L.A." → "Los Angeles"
    - Remove articles ("a", "an", "the") unless essential
    - Use digits for numbers: "1999" not "nineteen ninety-nine"

    3. Lists (comma/semicolon separated):
    - Apply rules 1 & 2 to each element
    - Keep the same separators

    Output ONLY the formatted answer - no explanations or extra text.
    """
    # original gaia instructions: YOUR FINAL ANSWER should be a number OR as few words as possible OR a comma separated list of numbers and/or strings. If you are asked for a number, don't use comma to write your number neither use units such as $ or percent sign unless specified otherwise. If you are asked for a string, don't use articles, neither abbreviations (e.g. for cities), and write the digits in plain text unless specified otherwise. If you are asked for a comma separated list, apply the above rules depending of whether the element to be put in the list is a number or a string.
    question: str = dspy.InputField(desc="The original question that was answered")
    raw_answer: Any = dspy.InputField(desc="The unformatted answer to be formatted")
    formatted_answer: str = dspy.OutputField(desc="Final formatted answer following all rules")
    

class FormatFinalAnswerModule(BaseModule):
    """Format final answer module."""
    
    def __init__(self):
        super().__init__(
            signature=FormatFinalAnswerSignature,
            instructions=FormatFinalAnswerSignature.instructions,
            module_type="format_final_answer"
        )