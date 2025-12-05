import datetime
import pytest
from typing import cast


@pytest.mark.integration
def test_wikipedia_search_via_tool_executor_node(mock_agent, mock_domain_router):
    """Test Wikipedia search through tool_executor_node - makes REAL Wikipedia API calls."""
    from exo.models.graph_states import ReActAgentState
    from exo.models.base import ToolCall, RouteEnum

    # Use mock agent with updated properties
    agent = mock_agent
    agent.query = "Search Wikipedia for Python programming language"
    agent.context = ""

    state = ReActAgentState()

    # Create required history for tool_executor_node (only router_history is needed)
    mock_router = mock_domain_router.model_copy(update={
        'route': RouteEnum.WIKIPEDIA.value,
        'route_rationale': "Using WIKIPEDIA route to search for pages"
    })

    state.router_history = [mock_router]

    # Create JSON tool call for wikipedia search
    tool_call = ToolCall(
        name="wikipedia_search",
        arguments={"query": "Python programming language", "total": 5}
    )
    state.tool_calls_history = [tool_call]

    # Execute through tool_executor_node - makes REAL Wikipedia API call
    command = agent.tool_executor_node(state)

    # Verify result from tool_executor_node
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]

    # Parse the JSON result (tool_executor_node returns JSON string)
    import json
    titles = json.loads(observation)

    assert isinstance(titles, list)
    assert len(titles) > 0
    assert any(isinstance(t, str) for t in titles)


@pytest.mark.integration
def test_wikipedia_page_content_and_sections_via_tool_executor_node(mock_agent, mock_domain_router):
    """Test Wikipedia page content and sections through tool_executor_node - makes REAL Wikipedia API calls."""
    from exo.models.graph_states import ReActAgentState
    from exo.models.base import ToolCall, RouteEnum
    from exo.models.signatures import DomainRouteSignature
    from exo.route_config import create_default_route_config

    # Use mock agent with updated properties
    agent = mock_agent
    agent.query = "Get Wikipedia page content and sections"
    agent.context = ""

    title = "Python (programming language)"

    # Test get_wikipedia_page_content
    state = ReActAgentState()

    mock_router = mock_domain_router.model_copy(update={
        'route': RouteEnum.WIKIPEDIA.value,
        'route_rationale': "Using WIKIPEDIA route to get page content"
    })

    state.router_history = [mock_router]

    tool_call = ToolCall(
        name="get_wikipedia_page_content",
        arguments={"title": title}
    )
    state.tool_calls_history = [tool_call]

    command = agent.tool_executor_node(state)
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]
    assert isinstance(observation, str) and len(observation) > 0
    # if this breaks, make the test less specific
    assert "[[Guido van Rossum]] began working on Python in the late 1980s " in observation

    # Test list_wikipedia_sections
    state.tool_calls_history = [ToolCall(
        name="list_wikipedia_sections",
        arguments={"title": title}
    )]

    command = agent.tool_executor_node(state)
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]

    import json
    sections = json.loads(observation)
    assert isinstance(sections, list)

    if sections:
        # Test get_wikipedia_section
        state.tool_calls_history = [ToolCall(
            name="get_wikipedia_section",
            arguments={"title": title, "section_index": 1}
        )]

        command = agent.tool_executor_node(state)
        assert command.goto == "reflection"
        update = cast(dict, command.update)
        assert "observations_history" in update
        observation = update["observations_history"][0]
        assert isinstance(observation, str)
        # import pdb; pdb.set_trace()
        assert "Object-oriented programming and structured programming are fully supported" in observation


@pytest.mark.integration
def test_wikipedia_revisions_via_tool_executor_node(mock_agent, mock_domain_router):
    """Test Wikipedia revisions through tool_executor_node - makes REAL Wikipedia API calls."""
    from exo.models.graph_states import ReActAgentState
    from exo.models.base import ToolCall, RouteEnum
    from exo.models.signatures import DomainRouteSignature
    from exo.route_config import create_default_route_config

    # Use mock agent with updated properties
    agent = mock_agent
    agent.query = "Get Wikipedia page revisions"
    agent.context = ""

    title = "Python (programming language)"

    # Test get_latest_revision_on_or_before
    state = ReActAgentState()

    mock_router = mock_domain_router.model_copy(update={
        'route': RouteEnum.WIKIPEDIA.value,
        'route_rationale': "Using WIKIPEDIA route to get revisions"
    })

    state.router_history = [mock_router]

    # Choose a stable past date
    dt = datetime.datetime(2023, 1, 1)

    tool_call = ToolCall(
        name="get_latest_revision_on_or_before",
        arguments={"page_title": title, "target_datetime": dt.isoformat()}
    )
    state.tool_calls_history = [tool_call]

    command = agent.tool_executor_node(state)
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]

    import json
    latest = json.loads(observation)
    # May be None if no revision on or before that date (unlikely), but type should be dict or None
    assert latest is None or isinstance(latest, dict)

    # Test get_revisions_in_chronological_range
    start = datetime.datetime(2022, 12, 1).isoformat()
    end = datetime.datetime(2023, 1, 15).isoformat()

    state.tool_calls_history = [ToolCall(
        name="get_revisions_in_chronological_range",
        arguments={
            "page_title": title,
            "chronological_start_datetime": start,
            "chronological_end_datetime": end
        }
    )]

    command = agent.tool_executor_node(state)
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]

    revs_result = json.loads(observation)
    revs = revs_result['revisions']
    assert isinstance(revs, list)
    first_rev = revs[0]

    # check revision is valid
    assert isinstance(first_rev["revid"], int)
    assert isinstance(first_rev["timestamp"], str)
    assert isinstance(first_rev["user"], str)
    assert isinstance(first_rev["comment"], str)

    # now get the revision content
    state.tool_calls_history = [ToolCall(
        name="list_wikipedia_sections",
        arguments={
            "title": title,
            "revision_id": first_rev["revid"],
        }
    )]
    command = agent.tool_executor_node(state)
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]

    sections_list = json.loads(observation)
    assert isinstance(sections_list, list)
    first_section = sections_list[0]
    assert isinstance(first_section["index"], int)
    assert isinstance(first_section["title"], str)
    assert isinstance(first_section["level"], int)
    assert isinstance(first_section["content_chars"], int)



@pytest.mark.integration
def test_wikipedia_timezone_handling(mock_agent, mock_domain_router):
    """Test Wikipedia revision functions handle timezone-aware and timezone-naive datetimes correctly."""
    from exo.models.graph_states import ReActAgentState
    from exo.models.base import ToolCall, RouteEnum
    import datetime

    # Use mock agent with updated properties
    agent = mock_agent
    agent.query = "Test timezone handling"
    agent.context = ""

    title = "Python (programming language)"

    # Test 1: Timezone-naive datetime (should work)
    state = ReActAgentState()

    mock_router = mock_domain_router.model_copy(update={
        'route': RouteEnum.WIKIPEDIA.value,
        'route_rationale': "Testing timezone-naive datetime"
    })
    state.router_history = [mock_router]

    # Create timezone-naive datetime
    naive_dt = datetime.datetime(2023, 1, 1)

    tool_call = ToolCall(
        name="get_latest_revision_on_or_before",
        arguments={"page_title": title, "target_datetime": naive_dt.isoformat()}
    )
    state.tool_calls_history = [tool_call]

    command = agent.tool_executor_node(state)
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]

    import json
    result = json.loads(observation)
    assert result is None or isinstance(result, dict)  # Should not crash

    # Test 2: Timezone-aware datetime (should also work after our fix)
    state.tool_calls_history = [ToolCall(
        name="get_latest_revision_on_or_before",
        arguments={"page_title": title, "target_datetime": "2023-01-01T00:00:00Z"}  # UTC timezone
    )]

    command = agent.tool_executor_node(state)
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]

    result = json.loads(observation)
    assert result is None or isinstance(result, dict)  # Should not crash with timezone-aware input

    # Test 3: Timezone-aware datetime range (should work)
    state.tool_calls_history = [ToolCall(
        name="get_revisions_in_chronological_range",
        arguments={
            "page_title": title,
            "chronological_start_datetime": "2022-12-01T00:00:00Z",
            "chronological_end_datetime": "2023-01-15T23:59:59Z"
        }
    )]

    command = agent.tool_executor_node(state)
    assert command.goto == "reflection"
    update = cast(dict, command.update)
    assert "observations_history" in update
    observation = update["observations_history"][0]

    result = json.loads(observation)
    assert isinstance(result, dict)  # Should return a dict and not crash
    revs = result['revisions']
    assert isinstance(revs, list)

