import pytest
from typing import cast


@pytest.mark.integration
def test_arxiv_search_query_via_tool_executor_node(mock_agent, mock_domain_router):
    """Test arxiv search by query through tool_executor_node - makes REAL arXiv API calls."""
    from exo.models.graph_states import ReActAgentState
    from exo.models.base import ToolCall, RouteEnum

    # Use mock agent with updated properties
    agent = mock_agent
    agent.query = "Search for transformer papers on arXiv"
    agent.context = ""

    state = ReActAgentState()

    # Create required history for tool_executor_node (only router_history is needed)
    mock_router = mock_domain_router.model_copy(update={
        'route': RouteEnum.ARXIV.value,
        'route_rationale': "Using ARXIV route to search for papers"
    })

    state.router_history = [mock_router]

    # Create JSON tool call for arxiv search by query
    tool_call = ToolCall(
        name="arxiv_search",
        arguments={
            "query": "transformer",
            "max_results": 5,
            "sort_by": "relevance",
            "sort_order": "descending"
        }
    )
    state.tool_calls_history = [tool_call]

    # Execute through tool_executor_node - makes REAL arXiv API call
    command = agent.tool_executor_node(state)

    # Verify result from tool_executor_node
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]

    # Parse the JSON result (tool_executor_node returns JSON string)
    import json
    results = json.loads(observation)

    assert isinstance(results, list)
    if results:
        r0 = results[0]
        assert isinstance(r0, dict)
        assert "title" in r0 and "pdf_url" in r0


@pytest.mark.integration
def test_arxiv_search_by_id_via_tool_executor_node(mock_agent, mock_domain_router):
    """Test arxiv search by ID through tool_executor_node - makes REAL arXiv API calls."""
    from exo.models.graph_states import ReActAgentState
    from exo.models.base import ToolCall, RouteEnum

    # Use mock agent with updated properties
    agent = mock_agent
    agent.query = "Search for specific arXiv paper by ID"
    agent.context = ""

    state = ReActAgentState()

    # Create required history for tool_executor_node (only router_history is needed)
    mock_router = mock_domain_router.model_copy(update={
        'route': RouteEnum.ARXIV.value,
        'route_rationale': "Using ARXIV route to search for specific paper"
    })

    state.router_history = [mock_router]

    # Create JSON tool call for arxiv search by ID
    tool_call = ToolCall(
        name="arxiv_search",
        arguments={"id_list": ["1706.03762"]}  # Attention Is All You Need
    )
    state.tool_calls_history = [tool_call]

    # Execute through tool_executor_node - makes REAL arXiv API call
    command = agent.tool_executor_node(state)

    # Verify result from tool_executor_node
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]

    # Parse the JSON result (tool_executor_node returns JSON string)
    import json
    results = json.loads(observation)

    assert isinstance(results, list)
    if results:
        r0 = results[0]
        assert isinstance(r0, dict)
        assert r0.get("pdf_url", "").startswith("http://arxiv.org/pdf/")

