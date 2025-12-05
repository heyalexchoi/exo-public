"""Browser_use domain modules for interactive browser automation."""

import dspy
from typing import Dict
from textwrap import dedent
from exo.models.signatures import ActionSignature
from exo.prompts.graph.react_agent.shared_instructions import (
    SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS,
)
from ..base import BaseModule


class BrowserUseActionModule(dspy.Module):
    """Consolidated browser_use action module with built-in retry logic.
    
    Combines strategic action planning with tactical tool call construction.
    Specialist module constructs precise browser automation sequences.
    """
    
    def __init__(self, route_tools: Dict[str, dspy.Tool]):
        super().__init__()
        
        browser_use_action_instructions = dedent(f"""
        {SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS}
        
        **Browser Use Action Module Specific Guidelines:**

        **Browser State:**
        - Shows current URL, open tabs, interactive elements indexed for actions, and visible page content.
        interactive
        - Interactive Elements: All interactive elements will be provided in format as [index]<type>text</type> where
            - index: Numeric identifier for interaction
            - type: HTML element type (button, input, etc.)
            - text: Element description

        **Element Interaction:**
        - ONLY interact with elements that have numeric [index] in browser_state
        - Link URLs are removed from browser_state.elements - you should navigate to a link by clicking it using its index
        - Elements marked with *[index] are NEW since last step - your previous action caused them to appear (e.g., dropdown suggestions after input_text)
        - Indentation (\t) shows parent-child DOM relationships
        - After input_text, you often need a follow-up action: select from dropdown, click search button, or press enter
        
        **Navigation & Page State:**
        - For research tasks, open NEW TAB instead of reusing current tab
        - Only scroll if more content exists beyond visible viewport (check if pixels below/above)
        - Can scroll by pages: num_pages=0.5 (half page), 2.0 (two pages)
        - If expected elements missing: try refresh, scroll, or navigate back
        - If page not fully loaded: use wait() action
        - Don't login unless necessary or you have credentials
        
        **Content Extraction:**
        - Use extract_page_content when you've found the right page and need to READ the entire page in a clean format
        - This extracts the full page content (not just viewport) in a more readable form - use it instead of scrolling when you just need to consume content, not interact
        - Processing modes:
          - content_markdown: main content only (best for articles/docs)
          - clean_markdown: full page as markdown
          - clean_html: full page as cleaned HTML
        
        **Efficiency Tips:**
        - When user specifies criteria (price, rating, location, product type), apply filters rather than browsing everything
        - Pattern: Search, then browse/interact to find the right page, then extract_page_content to read it (if needed)
        - If stuck with captcha/login on open-ended tasks, try alternative approaches (different site, accessible portions, web search)
        
        **Special Cases:**
        - PDF viewers: use describe_pdf on the url / path
        - Screenshots / Images: use describe_image on the url / path
        - Captchas: attempt if possible, otherwise use fallback strategies

        **Action Selection Rules:**
        - Facts can guide actions directly
        - Assumptions cannot - they must be verified first
        - If your planned action would resolve an open question, you must investigate that question first
        - Never construct specific URLs or make specific claims based on assumptions

        To verify assumptions: Usually use search tool to find and explore relevant pages, then navigate to specific resources once confirmed.

        Before acting, ask: "Would this action fail or be wrong if any current assumption is false?"
        If yes → verify the assumption first
        """)
        
        # Create base predictor
        base_predictor = BaseModule(
            signature=ActionSignature,
            instructions=browser_use_action_instructions,
            module_type="browser_use_action"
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
