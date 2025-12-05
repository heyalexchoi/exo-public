"""Metric for validating domain router outputs.

This metric is used with dspy.Refine to validate that the domain router
selects a valid route value.
"""

from typing import Dict, Any, List
import dspy
import logging

logger = logging.getLogger(__name__)


def domain_router_metric(
    args: Dict[str, Any],
    pred: dspy.Prediction,
) -> float:
    """Validate that the domain router prediction contains a valid route.
    
    This metric checks that the selected route exists in the available_routes
    that were passed as input to the domain router module.
    
    Args:
        args: Input arguments to the domain router module, including:
            - available_routes: List[Dict] with 'route' and 'functions' keys
        pred: DSPy prediction containing the 'route' field
        
    Returns:
        1.0 if the route is valid, 0.0 otherwise
        
    Examples:
        >>> refine = dspy.Refine(
        ...     module=domain_router_module,
        ...     N=3,
        ...     reward_fn=domain_router_metric,
        ...     threshold=1.0
        ... )
    """
    # Extract route from prediction
    route_value = pred.route if hasattr(pred, "route") else None
    
    if route_value is None:
        logger.warning("domain_router_metric: No 'route' field in prediction")
        return 0.0
    
    # Extract available routes from module inputs
    available_routes: List[Dict[str, Any]] = args.get("available_routes", [])
    if not available_routes:
        logger.warning("domain_router_metric: No 'available_routes' in args")
        return 0.0
    
    # Check if selected route is in available routes
    valid_route_values = [r["route"] for r in available_routes]
    
    if route_value not in valid_route_values:
        logger.warning(
            f"domain_router_metric: Invalid route '{route_value}'. "
            f"Available: {valid_route_values}"
        )
        return 0.0
    
    # All validations passed
    logger.info(f"domain_router_metric: Valid route: {route_value}")
    return 1.0

