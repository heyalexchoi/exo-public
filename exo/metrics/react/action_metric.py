"""Metric for validating consolidated action outputs.

This metric is used with dspy.Refine to validate that the consolidated action module
generates valid function names and arguments.
"""

from typing import Dict, Any, Callable
import dspy
from exo.utils.tool_utils import validate_and_parse_args, coerce_none_like_strings
import logging

logger = logging.getLogger(__name__)


def create_action_metric(
    route_tools: Dict[str, dspy.Tool]
) -> Callable[[Dict[str, Any], dspy.Prediction], float]:
    """Create a consolidated action metric with captured route_tools for full validation.
    
    This factory function creates a reward function for dspy.Refine that validates
    the consolidated action's output contains a valid function name and valid arguments.
    
    Args:
        route_tools: Dictionary mapping function names to dspy.Tool objects for the
                    current route. This is captured in the closure and used to validate
                    both function name and arguments against the tool's schema.
        
    Returns:
        A reward function compatible with dspy.Refine that returns 1.0 for valid
        actions and 0.0 for invalid actions.
        
    Examples:
        >>> from exo.route_config import get_default_routes_config
        >>> from exo.models.base import RouteEnum
        >>> routes_config = get_default_routes_config()
        >>> route_tools = routes_config[RouteEnum.CODE].tool_map
        >>> metric = create_action_metric(route_tools)
        >>> 
        >>> refine = dspy.Refine(
        ...     module=action_module,
        ...     N=3,
        ...     reward_fn=metric,
        ...     threshold=1.0
        ... )
    """
    def action_metric(
        args: Dict[str, Any],
        pred: dspy.Prediction,
    ) -> float:
        """Validate that the consolidated action prediction has valid function name and arguments.
        
        This metric checks:
        1. The function_name is not empty
        2. The function_name exists in route_tools
        3. The arguments are valid for the selected tool's schema
        
        Args:
            args: Input arguments to the action module (not used, but required by dspy.Refine)
            pred: DSPy prediction containing 'function_name' and 'arguments' fields
            
        Returns:
            1.0 if the action is valid, 0.0 otherwise
        """
        # Extract function_name from prediction
        function_name = pred.function_name if hasattr(pred, "function_name") else None
        
        # Check for empty function name
        if not function_name:
            logger.warning("action_metric: Empty or missing function_name in prediction")
            return 0.01
        
        # Validate function exists in route_tools (from closure)
        if function_name not in route_tools:
            available = list(route_tools.keys())
            logger.warning(
                f"action_metric: Invalid tool '{function_name}'. "
                f"Available: {available}"
            )
            return 0.02
        
        # Validate arguments against the tool's schema
        selected_tool = route_tools[function_name]
        arguments = pred.arguments if hasattr(pred, "arguments") else {}
        
        try:
            # Coerce none-like strings and validate arguments
            coerced_arguments = coerce_none_like_strings(arguments)
            validate_and_parse_args(tool=selected_tool, **coerced_arguments)
        except ValueError as e:
            logger.warning(
                f"action_metric: Invalid arguments for tool '{function_name}': {e}"
            )
            return 0.03
        
        # All validations passed
        logger.info(
            f"action_metric: Valid action - "
            f"function_name: {function_name}, arguments validated"
        )
        return 1.0
    
    return action_metric
