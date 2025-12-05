"""
Integration tests for VanillaReActModule describe tools.

Tests verify that vanilla describe tools work with real external calls,
using only context parameter (not full agent state like TaskAgentModule).
"""
import pytest
from typing import Literal
import logging
from exo.tools.web.browser_use_adapter import BrowserUseAdapter
from exo.graphs.code_interpreter import CodeInterpreterConnection

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@pytest.mark.integration
@pytest.mark.parametrize(
    "tool_call_name,url",
    [
        ("describe_image", "https://upload.wikimedia.org/wikipedia/commons/thumb/2/26/Jam%C3%B3n_de_Guijuelo_004_%28cropped%29_4.3.JPG/500px-Jam%C3%B3n_de_Guijuelo_004_%28cropped%29_4.3.JPG"),
        ("describe_audio", "/app/data/gaia/files/1f975.mp3"),  # local audio
        ("describe_audio", "https://cdn.freesound.org/previews/207/207994_1038806-lq.mp3"),  # remote audio
        ("describe_pdf", "https://arxiv.org/pdf/1706.03762.pdf"),  # easy remote pdf
    ],
)
def test_vanilla_describe_tools_integration(
    tool_call_name: Literal["describe_image", "describe_audio", "describe_pdf"],
    url: str,
    mock_vanilla_agent,
):
    """
    Test vanilla describe tools with real external calls.
    
    Verifies that vanilla describe tools work correctly with real URLs,
    using only context parameter (not full agent state like TaskAgentModule).
    """
    module = mock_vanilla_agent
    
    # Create real browser adapter and code interpreter
    browser_use_adapter = BrowserUseAdapter(
        agent_id='vanilla_integration_tests',
        cookie_file="/app/exo/tools/web/cookies.json",
        temp_dir="/app/data/.cache/browser_use_temp/vanilla_integration",
        headless=True,
    )
    
    code_interpreter = CodeInterpreterConnection(
        preload_variables={"__name__": "__main__"}
    )
    
    try:
        # Collect tools including vanilla describe wrappers
        all_tools = module._collect_all_tools(
            browser_use_adapter=browser_use_adapter,
            code_interpreter=code_interpreter,
        )
        
        # Get the describe tool
        assert tool_call_name in all_tools, f"Tool {tool_call_name} not found in collected tools"
        describe_tool = all_tools[tool_call_name]
        
        # Verify tool accepts context parameter
        assert "context" in describe_tool.args, "Tool should accept context parameter"
        assert "url_or_path" in describe_tool.args, "Tool should accept url_or_path parameter"
        
        # Call the tool with context (vanilla style - simple string, not full agent state)
        test_context = "Give a very short description. This is a test to verify the tool works."
        result = describe_tool(
            url_or_path=url,
            context=test_context,
        )
        
        # Verify result is a non-empty string
        assert isinstance(result, str), f"Expected string result, got {type(result)}"
        assert len(result.strip()) > 0, "Result should not be empty"
        
        # Verify no error indicators in result
        error_indicators = ["Error in", "Traceback", "Exception", "Failed", "ValueError", "TypeError"]
        for indicator in error_indicators:
            assert indicator not in result, f"Result contains error indicator '{indicator}': {result}"
        
        logger.info(f"Vanilla {tool_call_name} {url} passed. Result: {result[:100]}...")
        
    finally:
        # Cleanup
        browser_use_adapter.close()
        code_interpreter.close()


@pytest.mark.integration
def test_vanilla_describe_tools_error_handling(mock_vanilla_agent):
    """Test vanilla describe tools raise RuntimeError for invalid content types."""
    module = mock_vanilla_agent
    
    browser_use_adapter = BrowserUseAdapter(
        agent_id='vanilla_integration_tests',
        cookie_file="/app/exo/tools/web/cookies.json",
        temp_dir="/app/data/.cache/browser_use_temp/vanilla_integration",
        headless=True,
    )
    
    code_interpreter = CodeInterpreterConnection(
        preload_variables={"__name__": "__main__"}
    )
    
    try:
        all_tools = module._collect_all_tools(
            browser_use_adapter=browser_use_adapter,
            code_interpreter=code_interpreter,
        )
        
        describe_image_tool = all_tools["describe_image"]
        
        # Test with invalid URL (regular webpage, not image)
        invalid_url = "https://example.com"
        
        # Tool should raise RuntimeError for text-like content type
        with pytest.raises(RuntimeError) as exc_info:
            describe_image_tool(
                url_or_path=invalid_url,
                context="Test context",
            )
        
        # Verify error message mentions expected binary content
        error_msg = str(exc_info.value)
        assert "Expected binary content" in error_msg
        assert "received text-like content-type" in error_msg
        assert "text/html" in error_msg
        assert invalid_url in error_msg
        
        logger.info(f"Vanilla describe_image correctly raised RuntimeError: {error_msg}")
        
    finally:
        browser_use_adapter.close()
        code_interpreter.close()


@pytest.mark.integration
def test_vanilla_describe_tools_context_parameter_only(mock_vanilla_agent):
    """
    Verify vanilla describe modules receive only context parameter (not full agent state).
    
    Key difference from TaskAgentModule:
    - Vanilla: Simple context string (agent decides what to pass)
    - TaskAgent: Full agent state (procedural memory, facts, constraints, etc.)
    """
    module = mock_vanilla_agent
    
    browser_use_adapter = BrowserUseAdapter(
        agent_id='vanilla_integration_tests',
        cookie_file="/app/exo/tools/web/cookies.json",
        temp_dir="/app/data/.cache/browser_use_temp/vanilla_integration",
        headless=True,
    )
    
    code_interpreter = CodeInterpreterConnection(
        preload_variables={"__name__": "__main__"}
    )
    
    try:
        all_tools = module._collect_all_tools(
            browser_use_adapter=browser_use_adapter,
            code_interpreter=code_interpreter,
        )
        
        describe_image_tool = all_tools["describe_image"]
        
        # Verify tool signature only has context (not full agent state fields)
        tool_args = describe_image_tool.args
        assert "context" in tool_args
        assert "url_or_path" in tool_args
        
        # Verify context is a simple string parameter
        assert tool_args["context"]["type"] == "string"
        assert "Agent context" in tool_args["context"]["description"] or \
               "agent-provided context" in tool_args["context"]["description"].lower()
        
        # Verify NO agent state fields (procedural_memory, facts, constraints, etc.)
        agent_state_fields = [
            "procedural_memory", "facts", "constraints", 
            "open_questions", "assumptions", "working_plan"
        ]
        for field in agent_state_fields:
            assert field not in tool_args, \
                f"Vanilla describe tool should not have agent state field: {field}"
        
        logger.info("Vanilla describe tools context parameter verification passed.")
        
    finally:
        browser_use_adapter.close()
        code_interpreter.close()

