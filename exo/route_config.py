"""
DEPRECATED FOR NOW - I want to see how well this does with an action (function) router without a tool group router.

Route configuration for mapping routes to modules and tools.
"""

from typing import Dict, List
import dspy
from exo.tools import AVAILABLE_TOOLS
from exo.models.base import RouteEnum


# inherits from dspy.Module so that submodules get traversed by dspy optimizer and end up in named_submodules
class ReactAgentModuleRouteConfig():
    """Configuration for a route with required module instances and tool list."""

    route: RouteEnum
    tool_map: Dict[str, dspy.Tool]
    action_module: dspy.Module  # Consolidated action module
    
    def __init__(self, 
                 route: RouteEnum,
                 tool_map: Dict[str, dspy.Tool],
                 action_module: dspy.Module,
                 ):
        """
        Initialize route configuration.
        
        Args:
            route: The route enum value
            tool_map: Dictionary mapping tool names to dspy.Tool objects
            action_module: Instantiated DSPy module for consolidated action (planning + tool call)
        """
        if not isinstance(action_module, dspy.Module):
            raise ValueError(f"action_module must be a dspy.Module instance, got {type(action_module)}")
        if not tool_map and route != RouteEnum.BROWSER_USE:
            raise ValueError("tool_map cannot be empty")
            
        self.route = route
        self.tool_map = tool_map
        self.action_module = action_module


def get_default_tool_mapping() -> Dict[RouteEnum, Dict[str, dspy.Tool]]:
    """
    Get default tool mappings for each route.
    
    Returns:
        Dictionary mapping routes to map of their available tools where the key is the route enum 
        and the value is a dict of tool_name -> dspy.Tool
    """
    from exo.tools.web.browser_use_adapter import BrowserUseAdapter
    placeholder_browser_tools = BrowserUseAdapter.create_placeholder_browser_tools()
    return {
        
        RouteEnum.WIKIPEDIA: {
            "wikipedia_search": AVAILABLE_TOOLS["wikipedia_search"],
            "get_wikipedia_page_content": AVAILABLE_TOOLS["get_wikipedia_page_content"],
            "list_wikipedia_sections": AVAILABLE_TOOLS["list_wikipedia_sections"],
            "get_wikipedia_section": AVAILABLE_TOOLS["get_wikipedia_section"],
            "get_latest_revision_on_or_before": AVAILABLE_TOOLS["get_latest_revision_on_or_before"],
            "get_revisions_in_chronological_range": AVAILABLE_TOOLS["get_revisions_in_chronological_range"],
        },
        
        RouteEnum.ARXIV: {
            "arxiv_search": AVAILABLE_TOOLS["arxiv_search"],
            "describe_pdf": AVAILABLE_TOOLS["describe_pdf"],
        },
        
        RouteEnum.CODE: {
            "code_execute": AVAILABLE_TOOLS["code_execute"],
        },
        
        RouteEnum.BROWSER_USE: {
            **placeholder_browser_tools,
            "describe_image": AVAILABLE_TOOLS["describe_image"],
            "describe_audio": AVAILABLE_TOOLS["describe_audio"],
            "describe_pdf": AVAILABLE_TOOLS["describe_pdf"],
        },
        
        # RouteEnum.THINKING: {
            # TODO: "think" tool not yet available in AVAILABLE_TOOLS
        # },
        
        RouteEnum.MISC: {
            "describe_image": AVAILABLE_TOOLS["describe_image"],
            "describe_audio": AVAILABLE_TOOLS["describe_audio"],
            "describe_pdf": AVAILABLE_TOOLS["describe_pdf"],
            "final_answer": AVAILABLE_TOOLS["final_answer"],
            "not_final_answer_yet": AVAILABLE_TOOLS["not_final_answer_yet"],
        }
    }


def get_tool_names_for_route(route: RouteEnum) -> List[str]:
    """
    Get the tool names for a specific route.
    
    Args:
        route: The route to get tool names for
        
    Returns:
        List of tool names for this route
    """
    tool_mapping = get_default_tool_mapping()
    return list(tool_mapping[route].keys())


def get_tools_for_route(route: RouteEnum) -> Dict[str, dspy.Tool]:
    """
    Get the tools for a specific route.
    
    Args:
        route: The route to get tools for
        
    Returns:
        Dictionary containing the dspy.Tool objects for this route
    """
    tool_mapping = get_default_tool_mapping()
    return tool_mapping[route]


def create_default_route_config() -> Dict[RouteEnum, ReactAgentModuleRouteConfig]:
    """
    Create default route configurations with instantiated domain modules.
    
    For BROWSER_USE route, uses placeholder tools with correct schemas for validation
    and optimization. Real tool implementations are injected at runtime in 
    TaskAgentModule.forward() by swapping the .func attributes.
    
    Returns:
        Dictionary mapping routes to their configurations with module instances
    """
    
    from exo.dspy_modules.domain_modules import (
        WebSearchActionModule,
        WikipediaActionModule,
        ArxivActionModule,
        CodeActionModule,
        BrowserUseActionModule,
        ThinkingActionModule,
        MiscActionModule,
    )
    
    tool_mapping = get_default_tool_mapping()
    
    return {
        RouteEnum.BROWSER_USE: ReactAgentModuleRouteConfig(
            route=RouteEnum.BROWSER_USE,
            tool_map=tool_mapping[RouteEnum.BROWSER_USE],
            action_module=BrowserUseActionModule(route_tools=tool_mapping[RouteEnum.BROWSER_USE]),
        ),
        
        RouteEnum.WIKIPEDIA: ReactAgentModuleRouteConfig(
            route=RouteEnum.WIKIPEDIA,
            tool_map=tool_mapping[RouteEnum.WIKIPEDIA],
            action_module=WikipediaActionModule(route_tools=tool_mapping[RouteEnum.WIKIPEDIA]),
        ),
        
        RouteEnum.ARXIV: ReactAgentModuleRouteConfig(
            route=RouteEnum.ARXIV,
            tool_map=tool_mapping[RouteEnum.ARXIV],
            action_module=ArxivActionModule(route_tools=tool_mapping[RouteEnum.ARXIV]),
        ),
        
        RouteEnum.CODE: ReactAgentModuleRouteConfig(
            route=RouteEnum.CODE,
            tool_map=tool_mapping[RouteEnum.CODE],
            action_module=CodeActionModule(route_tools=tool_mapping[RouteEnum.CODE]),
        ),
        
        RouteEnum.MISC: ReactAgentModuleRouteConfig(
            route=RouteEnum.MISC,
            tool_map=tool_mapping[RouteEnum.MISC],
            action_module=MiscActionModule(route_tools=tool_mapping[RouteEnum.MISC]),
        )
    }
