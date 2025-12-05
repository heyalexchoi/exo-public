"""Metric for validating reflection module outputs.

This metric is used with dspy.Refine to validate that the reflection module
produces non-None values for all required output fields.
"""

from typing import Dict, Any, get_origin, get_args, Union
import dspy
import logging

from exo.models.signatures import ReflectionStepSignature

logger = logging.getLogger(__name__)


def _is_optional_field(field_annotation: type | None) -> bool:
    """Check if a field annotation is Optional (i.e., Union[X, None]).
    
    Args:
        field_annotation: The type annotation of the field (can be None)
        
    Returns:
        True if the field is Optional, False otherwise
    """
    if field_annotation is None:
        return False
    
    # Optional[X] is equivalent to Union[X, None]
    origin = get_origin(field_annotation)
    if origin is Union:
        args = get_args(field_annotation)
        return type(None) in args
    return False


def reflection_metric(
    args: Dict[str, Any],
    pred: dspy.Prediction,
) -> float:
    """Validate that the reflection prediction has non-None values for required fields.
    
    This metric checks that all required output fields (excluding Optional fields)
    are not None. This catches the case where dspy receives an empty LM response
    and silently sets all fields to None without raising an error.
    
    Args:
        args: Input arguments to the reflection module (not used but required by dspy.Refine)
        pred: DSPy prediction containing the reflection output fields
        
    Returns:
        1.0 if all required fields are present and not None, 0.0 otherwise
        
    Examples:
        >>> refine = dspy.Refine(
        ...     module=reflection_module,
        ...     N=3,
        ...     reward_fn=reflection_metric,
        ...     threshold=1.0
        ... )
    """
    # Dynamically get required output fields from signature (exclude Optional fields)
    required_fields = []
    for field_name, field_info in ReflectionStepSignature.output_fields.items():
        if not _is_optional_field(field_info.annotation):
            required_fields.append(field_name)
    
    # Check each required field
    for field_name in required_fields:
        if not hasattr(pred, field_name):
            logger.warning(
                f"reflection_metric: Missing field '{field_name}' in prediction"
            )
            return 0.0
        
        field_value = getattr(pred, field_name)
        
        if field_value is None:
            logger.warning(
                f"reflection_metric: Field '{field_name}' is None (possible empty LM response)"
            )
            return 0.0
        
        # For string fields, also check for empty strings
        if isinstance(field_value, str) and not field_value.strip():
            logger.warning(
                f"reflection_metric: Field '{field_name}' is empty string"
            )
            return 0.0
        
        # For list fields, we allow empty lists ([] is valid), but not None
        # Empty lists are semantically different from None
    
    # All validations passed
    logger.info("reflection_metric: All required fields are valid")
    return 1.0

