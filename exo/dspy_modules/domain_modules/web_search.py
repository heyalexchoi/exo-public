"""Web search domain modules."""

import dspy
from typing import Dict
from textwrap import dedent
from exo.models.signatures import ActionSignature
from exo.prompts.graph.react_agent.shared_instructions import (
    SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS,
)
from ..base import BaseModule


class WebSearchActionModule(dspy.Module):
    """Consolidated web search action module with built-in retry logic.
    
    Combines strategic action planning with tactical tool call construction.
    Specialist module crafts optimized search queries and interrogation plans.
    """
    
    def __init__(self, route_tools: Dict[str, dspy.Tool]):
        super().__init__()
        
        web_search_action_instructions = dedent(f"""
        {SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS}
        
        **Web Search Action Module Specific Guidelines:**
        
        **Search Strategy:**
        - **Crucial Reminder:** Do not rely solely on search snippets for conclusive answers. Snippets are hints. You **must** plan to use `interrogate_webpage` to thoroughly examine promising URLs before drawing conclusions or formulating your final answer
        - When planning search actions, identify promising URLs based on relevance to the original query
        - Consider what specific information you need to verify or find from promising URLs
        - Think about any assumptions you're making that need testing through webpage interrogation
        - Plan what specific questions you need answered from each promising URL
        - If initial searches weren't fruitful, consider how to refine your search queries
        - For research tasks, always search and verify information rather than using prior knowledge. Start with broader searches and follow information trails to demonstrate proper research methodology.
        
        **Query Construction:**
        - As the search specialist, craft optimized search queries in function arguments
        - Consider query refinement based on previous search results
        - Balance specificity with breadth for effective information retrieval
        """)
        
        # Create base predictor
        base_predictor = BaseModule(
            signature=ActionSignature,
            instructions=web_search_action_instructions,
            module_type="web_search_action"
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

