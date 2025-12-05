"""Describe Image module for processing images with agent context."""

from exo.prompts.graph.react_agent.shared_instructions import get_shared_describe_instructions
from exo.models.signatures import DescribeImageSignature
from .base import DescribeModule
from typing import Optional
import dspy


class DescribeImageModule(DescribeModule):
    """Module for describing images with agent context and task understanding."""
    
    def __init__(self, lm: Optional[dspy.LM] = None):
        instructions = get_shared_describe_instructions("image")
        super().__init__(
            signature=DescribeImageSignature,
            instructions=instructions,
            module_type="describe_image",
            lm=lm
        )