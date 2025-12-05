"""Base classes and protocols for tools."""
from typing import Any, Protocol, Callable, runtime_checkable, Optional, Union, List, Dict
from langchain_core.tools import BaseTool
from smolagents.tools import Tool as SmolAgentsTool
from logging import getLogger
import inspect
import io

logger = getLogger(__name__)


def make_tool_description(tool: Callable, name: str) -> str:
    """Create a formatted description for a tool, with psuedo func def signature, docstring, and usage tips when available.
    
    Args:
        tool: The tool to describe
        name: The name of the tool
        
    Returns:
        A formatted description string
    """
    raise NotImplementedError("make_tool_description is deprecated.")
    signature = str(inspect.signature(tool))
    docstring = inspect.getdoc(tool)
    
    assert docstring is not None
    
    if hasattr(tool, "usage_tips"):
        docstring += f"\n\nUsage Tips:\n{tool.usage_tips}"

    # More robust indentation handling
    lines = docstring.split("\n")
    indented_lines = ["    " + line if line.strip() else line for line in lines]
    indented_docstring = "\n".join(indented_lines)
    
    def_string = f"def {name}{signature}:\n    \"\"\"\n{indented_docstring}\n    \"\"\"\n"
    # exo.tools.base.AgentAnswer > AgentAnswer
    def_string = def_string.replace("exo.tools.base.AgentAnswer", "AgentAnswer")
    def_string = def_string.replace("exo.models.AgentAnswer", "AgentAnswer")

    return def_string


def make_class_description(cls: type) -> str:
    """Create a formatted description for a class.
    
    Args:
        cls: The class to describe

    """
    raise NotImplementedError("make_class_description is deprecated.")
    name = cls.__name__
    docstring = inspect.getdoc(cls)
    assert docstring is not None

    if hasattr(cls, "usage_tips"):
        docstring += f"\n\nUsage Tips:\n{getattr(cls, 'usage_tips')}"

    # More robust indentation handling
    lines = docstring.split("\n")
    indented_lines = ["    " + line if line.strip() else line for line in lines]
    indented_docstring = "\n".join(indented_lines)
    
    def_string = f"class {name}:\n    \"\"\"\n{indented_docstring}\n    \"\"\"\n"
    
    return def_string


# def make_name_and_short_description_list(tools: Dict[str, Callable]) -> List[str]:
#     """Create a list of name and short description pairs for a dictionary of tools.
    
#     Args:
#         tools: The dictionary of tools to describe
        
#     """
#     annotated_tools = []
#     for name, tool in tools.items():
#         short_description = ""
#         if hasattr(tool, "short_description"):
#             short_description = tool.short_description
#         else:
#             logger.warning(f"Tool {name} has no short description. Using first sentence / line from docstring.")
#             docstring = inspect.getdoc(tool)
#             if not docstring:
#                 logger.warning(f"Tool {name} has no docstring and will have no description.")
#             else:
#                 short_description = docstring.split(".")[0]
            
#         annotated_tools.append(f"{name}: {short_description}")

#     return annotated_tools


# def make_full_description_list(tools: Dict[str, Callable]) -> List[str]:
#     """Create a list of full descriptions for a dictionary of tools.
    
#     Args:
#         tools: The dictionary of tools to describe
        
#     """
#     return [
#         make_tool_description(tool=tool, name=name)
#         for name, tool in tools.items()
#     ]


# deprecate in favor of code interpreter level truncation
# def safe_print(*args: Any, **kwargs: Any) -> None:
#     """
#     Prints arguments like the built-in print, but truncates the output 
#     if it exceeds MAX_PRINT_CHARS to protect LLM context.

#     Args:
#         *args: Positional arguments to print.
#         **kwargs: Keyword arguments for the built-in print function 
#                   (e.g., sep, end, file).
#     """
#     # Capture the intended output of the print function into a string buffer
#     string_io = io.StringIO()
#     _kwargs = kwargs.copy() # Avoid modifying the original kwargs
#     _kwargs['file'] = string_io # Redirect output to the buffer
#     __builtins__.print(*args, **_kwargs)
#     output_string = string_io.getvalue()
#     string_io.close()

#     original_length = len(output_string)

#     if original_length > MAX_PRINT_CHARS:

#         # Truncate the original content directly
#         truncated_content = output_string[:MAX_PRINT_CHARS]
        
#         # Create a clear message indicating truncation by safe_print
#         truncation_message = f"... [safe_print: output truncated to {MAX_PRINT_CHARS} chars from {original_length}]"
        
#         # Combine truncated content and the message
#         final_output = truncated_content + truncation_message
        
#         # Use the original print's 'end' if provided, otherwise default '\n'
#         end_char = kwargs.get('end', '\n') 
        
#         # Use the system's actual print for the final output
#         __builtins__.print(final_output, end=end_char) 
#     else:
#         # If not truncating, print the original output directly
#         # Use the system's actual print for the final output
#         __builtins__.print(*args, **kwargs)
