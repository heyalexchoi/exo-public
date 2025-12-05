"""Thinking/reasoning domain modules."""

import dspy
from typing import Dict
from textwrap import dedent
from exo.models.signatures import ActionSignature
from exo.prompts.graph.react_agent.shared_instructions import (
    SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS,
)
from ..base import BaseModule


class ThinkingActionModule(dspy.Module):
    """Consolidated thinking/reasoning action module with built-in retry logic.
    
    Combines strategic action planning with tactical tool call construction.
    Specialist module constructs pure reasoning and logical analysis steps.
    """
    
    def __init__(self, route_tools: Dict[str, dspy.Tool]):
        super().__init__()
        
        thinking_action_instructions = dedent(f"""
        {SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS}
        
        **Thinking Action Module Specific Guidelines:**
        
        **Pure Reasoning Planning:**
        - Focus on logical analysis and reasoning patterns
        - Break down complex problems into component parts
        - Identify assumptions, premises, and logical connections
        - Consider alternative viewpoints and potential counterarguments
        - Plan systematic approach to reasoning through the problem
        - No external tools available - rely on internal reasoning
        
        **Reasoning Construction:**
        - As the reasoning specialist, construct clear logical arguments in function arguments
        - Break down complex reasoning into manageable steps
        - Explicitly state assumptions and logical dependencies
        """)
        
        # Create base predictor
        base_predictor = BaseModule(
            signature=ActionSignature,
            instructions=thinking_action_instructions,
            module_type="thinking_action"
        )
        
        # Wrap with Refine for automatic retries
        from exo.metrics.react import create_action_metric
        
        self.predict = dspy.Refine(
            module=base_predictor,
            N=3,
            reward_fn=create_action_metric(route_tools),
            threshold=1.0
        )
    
    def forward(self, **kwargs):
        return self.predict(**kwargs)

