import dspy
from typing import Any, Dict
from jsonschema import ValidationError, validate
from pydantic import TypeAdapter

def _is_optional_property_schema(prop_schema: dict) -> bool:
    # Treat schemas that allow null as optional
    t = prop_schema.get("type")
    if isinstance(t, list) and "null" in t:
        return True
    if t == "null":
        return True
    any_of = prop_schema.get("anyOf") or prop_schema.get("oneOf")
    if isinstance(any_of, list) and any(isinstance(s, dict) and s.get("type") == "null" for s in any_of):
        return True
    if prop_schema.get("nullable") is True:
        return True
    return False

def format_tool_as_litellm_function_call(tool: dspy.Tool) -> dict:
    # from dspy.Tool.format_as_litellm_function_call
    def format_as_litellm_function_call(tool):
        # Determine which properties are truly required: those without defaults and not Optional/nullable
        properties = tool.args or {}
        required_props = [
            name
            for name, schema in properties.items()
            if "default" not in schema and not _is_optional_property_schema(schema)
        ]
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.desc,
                "parameters": {
                    "type": "object",
                    "properties": tool.args,
                    "required": required_props,
                },
            },
        }
    return format_as_litellm_function_call(tool=tool)['function']


def validate_and_parse_args(tool: dspy.Tool, **kwargs: Any) -> Dict[str, Any]:
    """Validate and cast tool call arguments, enforcing required presence.

    Args:
        tool: The DSPy tool holding argument schemas and Python types.
        **kwargs: Arguments provided by the model/invoker.

    Returns:
        Parsed arguments, cast to the tool's declared Python types when available.

    Raises:
        ValueError: If unknown args are present (and the tool doesn't accept **kwargs),
            if required args are missing, or if schema/type validation fails.
    """
    properties: Dict[str, Any] = tool.args or {}

    # Enforce required presence based on schema: no default and not nullable/Optional
    required_props = [
        name
        for name, schema in properties.items()
        if "default" not in schema and not _is_optional_property_schema(schema)
    ]

    # Unknown argument check (respect tool.has_kwargs if available)
    allows_kwargs = bool(getattr(tool, "has_kwargs", False))
    if not allows_kwargs:
        unknown = [k for k in kwargs.keys() if k not in properties]
        if len(unknown) > 0:
            raise ValueError(f"Unknown argument(s): {', '.join(unknown)}")

    # Missing required arguments
    missing = [name for name in required_props if name not in kwargs]
    if len(missing) > 0:
        raise ValueError(f"Missing required argument(s): {', '.join(missing)}")

    # Validate provided args against JSON Schema and cast to declared types
    parsed_kwargs: Dict[str, Any] = {}
    arg_types: Dict[str, Any] = getattr(tool, "arg_types", {}) or {}
    for k, v in kwargs.items():
        if k in properties:
            schema = properties[k]
            instance = v.model_dump() if hasattr(v, "model_dump") else v
            try:
                # Validate if schema is meaningful: top-level type (not Any) or combinators
                type_str = schema.get("type")
                if (
                    (type_str is not None and type_str != "Any")
                    or any(key in schema for key in ("anyOf", "oneOf", "allOf"))
                ):
                    validate(instance=instance, schema=schema)
            except ValidationError as e:
                raise ValueError(f"Arg {k} is invalid: {e.message}")

        # Cast to declared Python type via Pydantic when available
        if k in arg_types and arg_types[k] is not Any:
            adapter = TypeAdapter(arg_types[k])
            parsed_kwargs[k] = adapter.validate_python(v)
        else:
            parsed_kwargs[k] = v

    return parsed_kwargs


def coerce_none_like_strings(obj: Any) -> Any:
    """Recursively coerce string representations of null to Python ``None``.

    This helper fixes a common issue where an LLM emits a "valid Python dict",
    but a downstream layer parses it as JSON. In those cases, Python's ``None``
    can appear as the literal string ``"None"`` (or ``"null"``). This function
    walks the input and converts such string values back to ``None``.

    Conversion is case-insensitive and applies at any nesting depth.

    Args:
        obj (Any): Arbitrary Python object (dict/list/primitive) to sanitize.

    Returns:
        Any: A new object with "none"/"null" strings replaced by ``None``.

    Example:
        >>> coerce_none_like_strings({"a": "None", "b": ["null", 1]})
        {'a': None, 'b': [None, 1]}
    """
    # Fast-path for strings
    if isinstance(obj, str):
        if obj == "None":
            return None
        
        return obj

    # Recurse into lists/tuples
    if isinstance(obj, list):
        return [coerce_none_like_strings(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(coerce_none_like_strings(v) for v in obj)

    # Recurse into dictionaries
    if isinstance(obj, dict):
        return {k: coerce_none_like_strings(v) for k, v in obj.items()}

    # Leave everything else unchanged
    return obj