"""Describe Audio module for processing audio files with agent context."""

from exo.prompts.graph.react_agent.shared_instructions import get_shared_describe_instructions
from exo.models.signatures import DescribeAudioSignature
from .base import DescribeModule
from typing import Optional
import dspy


class DescribeAudioModule(DescribeModule):
    """Module for describing audio files with agent context and task understanding."""
    
    def __init__(self, lm: Optional[dspy.LM] = None):
        instructions = get_shared_describe_instructions("audio")
        super().__init__(
            signature=DescribeAudioSignature,
            instructions=instructions,
            module_type="describe_audio",
            lm=lm
        )