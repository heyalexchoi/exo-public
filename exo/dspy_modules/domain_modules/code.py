"""Code execution domain modules."""

import dspy
from typing import Dict
from textwrap import dedent
from exo.models.signatures import ActionSignature
from exo.prompts.graph.react_agent.shared_instructions import (
    SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS,
)
from exo.tools.constants import PUBLIC_AUTHORIZED_IMPORTS
from ..base import BaseModule

AVAILABLE_PACKAGES = ', '.join(PUBLIC_AUTHORIZED_IMPORTS)


class CodeActionModule(dspy.Module):
    """Consolidated code execution action module with built-in retry logic.
    
    Combines strategic action planning with tactical tool call construction.
    Specialist module directly writes Python code in function arguments.
    """
    
    def __init__(self, route_tools: Dict[str, dspy.Tool]):
        super().__init__()
        
        code_action_instructions = dedent(f"""
        {SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS}
        
        **Code Action Module Specific Guidelines:**
        
        **Code-Specific Planning Guidance:**
        When analyzing your code's output:
        - Examine data types, shapes, lengths, and value previews carefully
        - Consider what aspects of the data need further exploration
        - Plan incremental steps - don't make assumptions about data structure
        - Think about what information would help verify your understanding
        - You cannot call other agents or interrogators
        
        **Code Planning Strategy:**
        - When planning actions on code execution results, identify what data structures and values were revealed
        - Consider what specific computations or analyses you need to perform next
        - Think about any assumptions you're making about data that need verification
        - Plan what specific questions you need answered through further code execution
        - If initial code attempts failed, consider how to debug or refine your approach
        
        **Code Construction:**
        - Write complete, executable Python code in the arguments
        - As the domain specialist, you write the actual code logic, not just descriptions
        - Ensure code is syntactically correct and uses only available packages
        - Include proper error handling and print statements for debugging
        
        Available packages: {AVAILABLE_PACKAGES}
        """)
        
        # Create base predictor
        base_predictor = BaseModule(
            signature=ActionSignature,
            instructions=code_action_instructions,
            module_type="code_action"
        )
        
        # Wrap with Refine for automatic retries with full validation
        from exo.metrics.react import create_action_metric
        
        self.predict = dspy.Refine(
            module=base_predictor,
            N=3,
            reward_fn=create_action_metric(route_tools),
            threshold=1.0
        )
    
    def forward(self, **kwargs):
        return self.predict(**kwargs)
