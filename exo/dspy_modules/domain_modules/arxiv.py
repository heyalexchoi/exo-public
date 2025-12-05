"""ArXiv domain modules."""

import dspy
from typing import Dict
from textwrap import dedent
from exo.models.signatures import ActionSignature
from exo.prompts.graph.react_agent.shared_instructions import (
    SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS,
)
from ..base import BaseModule


class ArxivActionModule(dspy.Module):
    """Consolidated ArXiv action module with built-in retry logic.
    
    Combines strategic action planning with tactical tool call construction.
    Specialist module constructs academic paper search and PDF interrogation strategies.
    """
    
    def __init__(self, route_tools: Dict[str, dspy.Tool]):
        super().__init__()
        
        arxiv_action_instructions = dedent(f"""
        {SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS}
        
        **ArXiv Action Module Specific Guidelines:**
        
        **Key Guidelines for ArXiv Planning:**
        When planning actions on arXiv search results:
        1. Analyze the relevance of papers based on titles, authors, and summaries
        2. Identify promising PDF URLs that may contain the answers to the query
        3. Consider what specific information you need to verify or find within those PDFs
        4. Think about how to refine your arXiv search if initial results aren't relevant
        5. Plan what specific details you need from each promising paper, potentially requiring PDF interrogation
        6. If a PDF has been interrogated, analyze the extracted information in relation to the original query
        
        **ArXiv Planning Strategy:**
        - When planning actions on search results, identify promising papers based on relevance to the original query
        - Consider what specific information you need to verify or find from promising PDF URLs
        - Think about any assumptions you're making that need testing through PDF interrogation
        - Plan what specific questions you need answered from each promising paper
        - If initial searches weren't fruitful, consider how to refine your search queries
        
        **Important:** Paper abstracts and summaries are only hints, not conclusive information
        
        **Query Construction:**
        - As the ArXiv specialist, construct optimized academic search queries in function arguments
        - Include relevant technical terms and author names when appropriate
        """)
        
        # Create base predictor
        base_predictor = BaseModule(
            signature=ActionSignature,
            instructions=arxiv_action_instructions,
            module_type="arxiv_action"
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

