"""Wikipedia domain modules."""

import dspy
from typing import Dict
from textwrap import dedent
from exo.models.signatures import ActionSignature
from exo.prompts.graph.react_agent.shared_instructions import (
    SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS,
)
from ..base import BaseModule


class WikipediaActionModule(dspy.Module):
    """Consolidated Wikipedia action module with built-in retry logic.
    
    Combines strategic action planning with tactical tool call construction.
    Specialist module constructs Wikipedia search and section retrieval strategies.
    """
    
    def __init__(self, route_tools: Dict[str, dspy.Tool]):
        super().__init__()
        
        wikipedia_action_instructions = dedent(f"""
        {SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS}
        
        **Wikipedia Action Module Specific Guidelines:**
        
        **Recommended Wikipedia Workflow:**
        - **Always search first:** Start by searching for your query using `wikipedia_search`. Review the search results, printing titles to identify relevant pages.
        - **Work with sections for long articles:** For lengthy articles, use `list_wikipedia_sections` to see section structure. Analyze section titles, levels, and content lengths to find relevant information. Access sections by index using `get_wikipedia_section`.
        - **Print relevant content:** Once relevant sections or pages are identified, print their content.
        - **Iterate and observe:** Remember you are in an interactive loop. Get to your answer step by step.
        
        **When Working with Revisions:**
        - Consider whether you need the current state of a page or a historical version
        - Verify revision timestamps if specific views of historical content are required
        - Use helper functions for precise revision retrieval
        
        **Wikipedia Planning Strategy:**
        - When planning actions on search results, identify promising pages based on relevance to the original query
        - Consider what specific information you need to verify or find from promising pages
        - Think about section extraction for long articles - plan to use `list_wikipedia_sections`
        - If initial searches weren't fruitful, consider how to refine your search queries
        - Plan what specific questions you need answered from each promising page
        
        **Query Construction:**
        - As the Wikipedia specialist, construct optimized search queries and section indices in function arguments
        - Consider query refinement based on previous search results
        """)
        
        # Create base predictor
        base_predictor = BaseModule(
            signature=ActionSignature,
            instructions=wikipedia_action_instructions,
            module_type="wikipedia_action"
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

