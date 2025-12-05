"""Describe PDF module for processing PDF files with agent context."""

from exo.prompts.graph.react_agent.shared_instructions import get_shared_describe_instructions
from exo.models.signatures import DescribePDFSignature
from .base import DescribeModule
from typing import Optional
import dspy


class DescribePDFModule(DescribeModule):
    """Module for describing PDF files with agent context and task understanding."""
    
    def __init__(self, lm: Optional[dspy.LM] = None):
        instructions = get_shared_describe_instructions("PDF")
        super().__init__(
            signature=DescribePDFSignature,
            instructions=instructions,
            module_type="describe_pdf",
            lm=lm
        )