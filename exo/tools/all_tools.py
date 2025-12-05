from typing import Dict, Callable
import dspy
from .code_execute import code_execute
from .final_answer import final_answer, not_final_answer_yet
from .web.search import tavily_web_search
from .wiki import (
    wikipedia_search,
    get_wikipedia_page_content,
    list_wikipedia_sections,
    get_wikipedia_section,
    get_latest_revision_on_or_before,
    get_revisions_in_chronological_range,
)
from .arxiv import (
    arxiv_search,
)
from .describe import (
    describe_image,
    describe_audio,
    describe_pdf,
)

tool_function_map: Dict[str, Callable] = {
        # web_search route
        "tavily_web_search": tavily_web_search,

        # wikipedia route
        "wikipedia_search": wikipedia_search,
        "get_wikipedia_page_content": get_wikipedia_page_content,
        "list_wikipedia_sections": list_wikipedia_sections,
        "get_wikipedia_section": get_wikipedia_section,
        "get_latest_revision_on_or_before": get_latest_revision_on_or_before,
        "get_revisions_in_chronological_range": get_revisions_in_chronological_range,

        # arxiv route
        "arxiv_search": arxiv_search,

        # code route
        "code_execute": code_execute,

        # misc route
        "describe_image": describe_image,
        "describe_audio": describe_audio,
        "describe_pdf": describe_pdf,

        # shared
        "final_answer": final_answer,
        "not_final_answer_yet": not_final_answer_yet,
    }

# wrap in dspy.Tool if not already. can set up dspy.Tool ahead of time.
AVAILABLE_TOOLS: Dict[str, dspy.Tool] = {
    key: dspy.Tool(tool) if not isinstance(tool, dspy.Tool) else tool
    for key, tool in tool_function_map.items()
}