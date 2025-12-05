"""Miscellaneous/multimodal domain modules."""

import dspy
from typing import Dict
from textwrap import dedent
from exo.models.signatures import ActionSignature
from exo.prompts.graph.react_agent.shared_instructions import (
    SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS,
)
from ..base import BaseModule


class MiscActionModule(dspy.Module):
    """Consolidated miscellaneous/multimodal action module with built-in retry logic.
    
    Combines strategic action planning with tactical tool call construction.
    Specialist module handles multimodal content and interrogation strategies.
    """
    
    def __init__(self, route_tools: Dict[str, dspy.Tool]):
        super().__init__()
        
        misc_action_instructions = dedent(f"""        
        {SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS}
        
        **Miscellaneous Action Module Specific Guidelines:**
        
        **Multimodal Analysis Planning:**
        - Consider what type of media or content you're working with
        - Plan appropriate interrogation strategy based on content type
        - Think about what specific information you need to extract
        - Consider the context and purpose of the analysis
        - Plan how to structure interrogation prompts for best results

        **Final Answer:**
        - Parse the question to identify what specific term is being asked for
        - Output ONLY that term - not explanations, context, or identifying information
        - Common pattern: "Find which X... and tell me Y" → output only Y, not X
        - Examples:
          - Q: "Which laptop costs more and tell me the price" → "2499" NOT "MacBook Pro 16 costs more at $2499"
          - Q: "What location name in the scene heading" → "HEART O' THE CITY HOTEL" NOT "INT. HEART O' THE CITY HOTEL - NIGHT"
        
        **Content Construction:**
        - As the multimodal specialist, construct appropriate interrogation prompts in function arguments
        - Tailor prompts to specific content type (image, PDF, audio, etc.)
        - Structure prompts for optimal information extraction
        """)
        
        # Create base predictor
        base_predictor = BaseModule(
            signature=ActionSignature,
            instructions=misc_action_instructions,
            module_type="misc_action"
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
