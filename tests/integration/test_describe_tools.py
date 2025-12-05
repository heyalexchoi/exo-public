import pytest
from typing import Literal, cast
import logging
from exo.models.graph_states import ReActAgentState
from exo.models.base import ToolCall, RouteEnum
from exo.graphs.react_agent import ReActAgent
from exo.models.signatures import DomainRouteSignature



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@pytest.mark.integration
@pytest.mark.parametrize(
    "tool_call_name,url",
    [
        ("describe_image", "https://upload.wikimedia.org/wikipedia/commons/thumb/2/26/Jam%C3%B3n_de_Guijuelo_004_%28cropped%29_4.3.JPG/500px-Jam%C3%B3n_de_Guijuelo_004_%28cropped%29_4.3.JPG"),
        ("describe_audio", "/app/data/gaia/files/1f975.mp3"), # local audio
        ("describe_audio", "https://cdn.freesound.org/previews/207/207994_1038806-lq.mp3"), # remote audio
        ("describe_pdf", "https://arxiv.org/pdf/1706.03762.pdf"), # easy remote pdf
        # the pdfs are mostly cookie testing now.
        ("describe_pdf", "https://iopscience.iop.org/article/10.3847/2041-8213/acd54b/pdf"), # this site actually seems to captcha all first time visitors
        ("describe_pdf", "https://chem.libretexts.org/@api/deki/pages/52961/pdf/1.E%253A%2bExercises.pdf"), # had some errors here
        ("describe_pdf", "https://www.zobodat.at/pdf/Atalanta_41_0335-0347.pdf"),
        ("describe_pdf", "https://library.oapen.org/bitstream/handle/20.500.12657/49617/9789461664174.pdf?sequence=1"), 
    ],
)
def test_describe_tools_via_tool_executor_node(
    tool_call_name: Literal["describe_image", "describe_audio", "describe_pdf"], 
    url: str, 
    mock_agent, 
    mock_domain_router,
    ):
    """Test describe tools by calling tool_executor_node with JSON tool calls - makes REAL external calls."""
    from exo.models.graph_states import ReActAgentState
    from exo.models.base import ToolCall, RouteEnum

    # Use mock agent with updated properties
    agent = mock_agent
    agent.query = "Give very short description. This is a test just to see if you respond."
    agent.context = ""

    state = ReActAgentState()

    # Create required history for tool_executor_node (only router_history is needed)
    mock_router = mock_domain_router.model_copy(update={
        'route': RouteEnum.MISC.value,
        'route_rationale': f"Using MISC route to {tool_call_name.replace('_', ' ')}"
    })

    state.router_history = [mock_router]

    # Create JSON tool call that tool_executor_node will process
    tool_call = ToolCall(
        name=tool_call_name,
        arguments={"url_or_path": url}
    )
    state.tool_calls_history = [tool_call]

    # Execute through tool_executor_node - this makes the REAL external calls
    command = agent.tool_executor_node(state)

    # Verify result from tool_executor_node
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]
    assert isinstance(observation, str)
    assert len(observation.strip()) > 0
    error_indicators = ["Error in", "Traceback", "Exception", "Failed", "ValueError", "TypeError"]
    for indicator in error_indicators:
        assert indicator not in observation, f"Observation contains error indicator '{indicator}': {observation}"

    logger.info(f"{tool_call_name} {url} passed. Observation: {observation}")


@pytest.mark.integration
def test_describe_tools_error(mock_agent: ReActAgent, mock_domain_router: DomainRouteSignature):
    """Test describe tools error handling. eg: error string in observation"""
    # Use mock agent with updated properties
    agent = mock_agent
    agent.query = "Give very short description. This is a test just to see if you respond."
    agent.context = ""

    tool_call_name = "describe_image"
    url = "https://example.com" # regular webpage, not image

    state = ReActAgentState()

    # Create required history for tool_executor_node (only router_history is needed)
    mock_router = mock_domain_router.model_copy(update={
        'route': RouteEnum.MISC.value,
        'route_rationale': f"Using MISC route to {tool_call_name.replace('_', ' ')}"
    })

    state.router_history = [mock_router]

    # Create JSON tool call that tool_executor_node will process
    tool_call = ToolCall(
        name=tool_call_name,
        arguments={"url_or_path": url}
    )
    state.tool_calls_history = [tool_call]

    # Execute through tool_executor_node - this makes the REAL external calls
    command = agent.tool_executor_node(state)

    # Verify result from tool_executor_node
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]
    assert isinstance(observation, str)
    assert len(observation.strip()) > 0
    error_indicators = ["Error in", "Traceback", "Exception", "Failed", "ValueError", "TypeError"]
    
    assert any(indicator in observation for indicator in error_indicators), f"Observation does not contain error indicator: {observation}"
