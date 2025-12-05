"""Domain router module."""

import dspy
from exo.models.signatures import DomainRouteSignature
from .base import BaseModule

DOMAIN_ROUTER_INSTRUCTIONS = """
You are the module domain router for an agent working on a task. 

Carefully examine your inputs, consider potential next steps, and choose the best route from available routes for the next action.

The route you select will determine which domain specialist module will be used to plan and execute the next action.

Heuristics:
- If the subtask mentions searching the web or viewing or interacting with web pages, choose 'browser_use'. You should prefer 'browser_use' for general information gathering, unless one of the specialized routes below seems more appropriate.
- If the subtask requires fetching Wikipedia revisions or content, choose 'wikipedia'.
- If the subtask requires searching arXiv, choose 'arxiv'.
- If the subtask requires computation, opening files, writing/running Python, or data analysis, choose 'code'. Consider whether the task is better solved with code, or using other tools to interact and observe.
- If the subtask requires processing an image, audio, text, or a pdf, or if the final answer has been found, choose 'misc'.
"""

class DomainRouterModule(dspy.Module):
    """
    Domain router module with built-in retry logic.
    
    Automatically wraps the base predictor with dspy.Refine to retry on invalid routes.
    """
    
    def __init__(self):
        super().__init__()
        
        # Create base predictor
        base_predictor = BaseModule(
            signature=DomainRouteSignature,
            instructions=DOMAIN_ROUTER_INSTRUCTIONS,
            module_type="domain_router"
        )
        
        # Wrap with Refine for automatic retries on invalid routes
        from exo.metrics.react import domain_router_metric
        
        self.predict = dspy.Refine(
            module=base_predictor,
            N=3,
            reward_fn=domain_router_metric,
            threshold=1.0
        )
    
    def forward(self, **kwargs):
        return self.predict(**kwargs)
