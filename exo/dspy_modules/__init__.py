"""DSPy modules for the agent system."""

from .task_agent_module import TaskAgentModule
from .vanilla_react_module import VanillaReActModule
from exo.route_config import RouteEnum, ReactAgentModuleRouteConfig, get_default_tool_mapping, get_tools_for_route
from .domain_modules import (
    # WebSearchActionPlanModule, WebSearchActionToolCallModule,  # DEPRECATED
    # WikipediaActionPlanModule, WikipediaActionToolCallModule,  # DEPRECATED
    # ArxivActionPlanModule, ArxivActionToolCallModule,  # DEPRECATED
    # CodeActionPlanModule, CodeActionToolCallModule,  # DEPRECATED
    # BrowserUseActionPlanModule, BrowserUseActionToolCallModule,  # DEPRECATED
    # ThinkingActionPlanModule, ThinkingActionToolCallModule,  # DEPRECATED
    # MiscActionPlanModule, MiscActionToolCallModule,  # DEPRECATED
    WebSearchActionModule,
    WikipediaActionModule,
    ArxivActionModule,
    CodeActionModule,
    BrowserUseActionModule,
    ThinkingActionModule,
    MiscActionModule,
)
from .reflection_module import ReflectionModule
from .review_final_answer_module import ReviewFinalAnswerModule
from .domain_router import DomainRouterModule

__all__ = [
    'TaskAgentModule',
    'VanillaReActModule',
    'RouteEnum', 
    'ReactAgentModuleRouteConfig',
    'get_default_tool_mapping',
    'get_tools_for_route',
    # 'WebSearchActionPlanModule',  # DEPRECATED
    # 'WebSearchActionToolCallModule',  # DEPRECATED
    # 'WikipediaActionPlanModule',  # DEPRECATED
    # 'WikipediaActionToolCallModule',  # DEPRECATED
    # 'ArxivActionPlanModule',  # DEPRECATED
    # 'ArxivActionToolCallModule',  # DEPRECATED
    # 'CodeActionPlanModule',  # DEPRECATED
    # 'CodeActionToolCallModule',  # DEPRECATED
    # 'BrowserUseActionPlanModule',  # DEPRECATED
    # 'BrowserUseActionToolCallModule',  # DEPRECATED
    # 'ThinkingActionPlanModule',  # DEPRECATED
    # 'ThinkingActionToolCallModule',  # DEPRECATED
    # 'MiscActionPlanModule',  # DEPRECATED
    # 'MiscActionToolCallModule',  # DEPRECATED
    'WebSearchActionModule',
    'WikipediaActionModule',
    'ArxivActionModule',
    'CodeActionModule',
    'BrowserUseActionModule',
    'ThinkingActionModule',
    'MiscActionModule',
    'DomainRouterModule',
    'ReviewFinalAnswerModule',
    'ReflectionModule',
]
