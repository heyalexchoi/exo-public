import pytest
from typing import cast
import json


@pytest.mark.integration
def test_browser_use_search_via_tool_executor_node(mock_agent, mock_domain_router):
    """Test browser web search through tool_executor_node - makes REAL web search API calls."""
    from exo.models.graph_states import ReActAgentState
    from exo.models.base import ToolCall, RouteEnum


    # Use mock agent with updated properties
    agent = mock_agent
    agent.query = "Search for DSPy framework"
    agent.context = ""

    state = ReActAgentState()

    # Create required history for tool_executor_node (only router_history is needed)
    mock_router = mock_domain_router.model_copy(update={
        'route': RouteEnum.BROWSER_USE.value,
        'route_rationale': "Using BROWSER_USE route to search for DSPy framework"
    })

    state.router_history = [mock_router]

    # Create JSON tool call for tavily web search
    tool_call = ToolCall(
        name="search",
        arguments={
            "query": "DSPy",
        }
    )
    state.tool_calls_history = [tool_call]

    # Execute through tool_executor_node - makes REAL Tavily API call
    command = agent.tool_executor_node(state)

    # Verify result from tool_executor_node
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]

    # Parse the JSON result (tool_executor_node returns JSON string)
    import json
    result = json.loads(observation)

    assert isinstance(result, dict)
    assert "extracted_content" in result
    assert "browser_state" in result
    
    assert "[Start of page]" in result['browser_state']['elements']
    assert "DSPy" in result['browser_state']['elements']

@pytest.mark.integration
def test_browser_use_extract_page_content_via_tool_executor_node(mock_agent, mock_domain_router):
    """Test browser_use extract_page_content through tool_executor_node - makes REAL HTTP requests."""
    from exo.models.graph_states import ReActAgentState
    from exo.models.base import ToolCall, RouteEnum

    agent = mock_agent
    state = ReActAgentState()

    # Use BROWSER_USE route
    browser_use_router = mock_domain_router.model_copy(update={
        'route': RouteEnum.BROWSER_USE.value,
        'route_rationale': "Using BROWSER_USE route to navigate and extract page content"
    })
    state.router_history = [browser_use_router]

    # Step 1: Navigate to URL using go_to_url
    go_to_url_call = ToolCall(
        name="go_to_url",
        arguments={"url": "https://dspy.ai/"},
    )
    state.tool_calls_history = [go_to_url_call]
    
    command = agent.tool_executor_node(state)
    assert command.goto == "reflection"

    assert 'observations_history' in command.update
    assert 'browser_state' in command.update['observations_history'][0]
    # import pdb; pdb.set_trace()
    observation = command.update['observations_history'][0]
    result = json.loads(observation)
    browser_state = result['browser_state']
    assert 'elements' in browser_state
    assert "dspy.ai" in browser_state['url']
    assert 'DSPy is a declarative framework for building modular AI software' in browser_state['elements']
    
    # Step 2: Extract page content using extract_page_content
    extract_content_call = ToolCall(
        name="extract_page_content",
        arguments={
            "processing": "content_markdown",
            "include_metadata": True,
        },
    )
    state.tool_calls_history = [extract_content_call]
    
    command = agent.tool_executor_node(state)
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]

    # Parse the JSON result
    result = json.loads(observation)

    # Verify result structure
    assert isinstance(result, dict)
    assert result["url"].startswith("https://dspy.ai")
    assert isinstance(result["content"], str) and len(result["content"]) > 0
    assert "DSPy is a declarative framework for building modular AI software" in result["content"]
    assert result["content_format"] == "markdown"
    
    # Verify metadata extraction
    assert "metadata" in result
    assert isinstance(result["metadata"], dict)
        

@pytest.mark.integration  
@pytest.mark.parametrize(
    "url, expected_content",
    [
        ("https://scikit-learn.org/0.19/whats_new.html", "Release"),
        ("https://www.python.org/", "Python"),
        ("https://www.redfin.com/HI/Pearl-City/2072-Akaikai-Loop-96782/home/91455538", "HiCentral MLS #202324462"),

        # zillow anti-bot is tough to beat
        # ("https://www.zillow.com/homedetails/2072-Akaikai-Loop-Pearl-City-HI-96782/702713_zpid/", "$1,190,000"),
    ],
)
def test_browser_use_extract_page_content_direct(url: str, expected_content: str, mock_agent):
    """Test browser_use extract_page_content with direct adapter calls - makes REAL HTTP requests."""
    # Navigate to URL first
    mock_agent.browser_use_adapter.create_sync_tools()["go_to_url"](url=url, new_tab=False)
    
    # Extract page content
    result = mock_agent.browser_use_adapter.extract_page_content(
        processing="content_markdown",
        include_metadata=True
    )
    
    assert result.url == url
    assert result.content
    assert result.content_format == "markdown"
    assert expected_content.lower() in result.content.lower()
    
    # Verify metadata if present
    if result.metadata:
        assert result.metadata.title or result.metadata.description

