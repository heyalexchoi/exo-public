"""
Unit tests for VanillaReActModule.

Tests cover:
- Tool collection and replacement logic
- Resource cleanup (browser/code interpreter)
- Basic execution flow with mocked dspy.ReAct
- Vanilla describe tool wrappers (context parameter only)
- Error handling
"""
import pytest
from unittest.mock import MagicMock, patch, Mock
from exo.dspy_modules.vanilla_react_module import VanillaReActModule, VanillaReActInnerSignature
from exo.tools.web.browser_use_adapter import BrowserUseAdapter
from exo.graphs.code_interpreter import CodeInterpreterConnection
from exo.route_config import create_default_route_config
from exo.models.base import RouteEnum
# Note: MockDspyModule fixture is inherited from tests/conftest.py
# Vanilla fixtures are in tests/vanilla/conftest.py (auto-discovered by pytest)
import dspy


class TestVanillaReActModuleToolCollection:
    """Test tool collection and replacement logic."""
    
    def test_collect_all_tools_returns_dict(self, mock_vanilla_react_module):
        """Verify _collect_all_tools returns a dictionary."""
        module = mock_vanilla_react_module
        
        # Create mock browser adapter and code interpreter
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {
            "extract_page_content": MagicMock(),
        }
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        # Call _collect_all_tools
        all_tools = module._collect_all_tools(
            browser_use_adapter=mock_browser_adapter,
            code_interpreter=mock_code_interpreter,
        )
        
        # Verify it's a dict with tools
        assert isinstance(all_tools, dict)
        assert len(all_tools) > 0
    
    def test_collect_all_tools_replaces_browser_tools(self, mock_vanilla_react_module):
        """Verify browser tools are replaced with real BrowserUseAdapter implementations."""
        module = mock_vanilla_react_module
        
        # Create mock browser adapter with real tools
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        real_browser_tool = dspy.Tool(
            func=lambda x: "browser result",
            name="extract_page_content",
            desc="Extract page content",
        )
        mock_browser_adapter.create_sync_tools.return_value = {
            "extract_page_content": real_browser_tool,
        }
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        all_tools = module._collect_all_tools(
            browser_use_adapter=mock_browser_adapter,
            code_interpreter=mock_code_interpreter,
        )
        
        # Verify browser tool was replaced (not placeholder)
        assert "extract_page_content" in all_tools
        assert all_tools["extract_page_content"] == real_browser_tool
    
    def test_collect_all_tools_replaces_code_execute(self, mock_vanilla_react_module):
        """Verify code_execute is replaced with real CodeInterpreterConnection."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        mock_code_interpreter.sync_execute_code.return_value = (
            None, "Code executed", None
        )
        
        all_tools = module._collect_all_tools(
            browser_use_adapter=mock_browser_adapter,
            code_interpreter=mock_code_interpreter,
        )
        
        # Verify code_execute tool exists and was replaced
        assert "code_execute" in all_tools
        code_execute_tool = all_tools["code_execute"]
        
        # Verify it's a dspy.Tool instance
        assert isinstance(code_execute_tool, dspy.Tool)
        
        # Verify the tool's underlying function exists and can be accessed
        # dspy.Tool stores the function, verify it's callable
        assert callable(code_execute_tool)
        
        # Verify code_interpreter would be called when tool is used
        # (actual invocation tested in integration tests to avoid dspy.Tool calling complexity)
        # The tool creation ensures code_interpreter is referenced in the closure
    
    def test_collect_all_tools_replaces_describe_tools(self, mock_vanilla_react_module):
        """Verify describe tools are replaced with vanilla module wrappers."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        all_tools = module._collect_all_tools(
            browser_use_adapter=mock_browser_adapter,
            code_interpreter=mock_code_interpreter,
        )
        
        # Verify describe tools exist
        assert "describe_image" in all_tools
        assert "describe_audio" in all_tools
        assert "describe_pdf" in all_tools
        
        # Verify describe tools accept context parameter
        describe_image_tool = all_tools["describe_image"]
        assert "context" in describe_image_tool.args
        assert "url_or_path" in describe_image_tool.args
    
    def test_collect_all_tools_no_duplicates(self, mock_vanilla_react_module):
        """Verify no duplicate tools (e.g., describe_pdf appears in multiple routes)."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        all_tools = module._collect_all_tools(
            browser_use_adapter=mock_browser_adapter,
            code_interpreter=mock_code_interpreter,
        )
        
        # Verify describe_pdf only appears once
        tool_names = list(all_tools.keys())
        assert tool_names.count("describe_pdf") == 1
        
        # Verify all tool names are unique
        assert len(tool_names) == len(set(tool_names))


class TestVanillaReActModuleResourceCleanup:
    """Test resource cleanup in finally block."""
    
    def test_resource_cleanup_browser_adapter(self, mock_vanilla_react_module):
        """Verify browser_use_adapter.close() is called in finally block."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        # Mock dspy.ReAct to return immediately
        mock_react_result = MagicMock()
        mock_react_result.answer = "Test answer"
        
        with patch('dspy.ReAct') as mock_react_class:
            mock_react_instance = MagicMock()
            mock_react_instance.return_value = mock_react_result
            mock_react_class.return_value = mock_react_instance
            
            # Mock FormatFinalAnswerModule
            with patch.object(module.format_final_answer_module, 'forward') as mock_format:
                mock_format.return_value = dspy.Prediction(formatted_answer="Formatted answer")
                
                # Mock BrowserUseAdapter and CodeInterpreterConnection constructors
                with patch('exo.dspy_modules.vanilla_react_module.BrowserUseAdapter') as mock_browser_class:
                    with patch('exo.dspy_modules.vanilla_react_module.CodeInterpreterConnection') as mock_code_class:
                        mock_browser_class.return_value = mock_browser_adapter
                        mock_code_class.return_value = mock_code_interpreter
                        
                        # Execute forward
                        result = module.forward(
                            task_id="test_001",
                            question="Test question",
                            context="Test context",
                            level=1,
                            number_of_steps=2,
                        )
                        
                        # Verify cleanup was called
                        assert result.answer == "Formatted answer"
                        mock_browser_adapter.close.assert_called_once()
    
    def test_resource_cleanup_code_interpreter(self, mock_vanilla_react_module):
        """Verify code_interpreter.close() is called in finally block."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        mock_react_result = MagicMock()
        mock_react_result.answer = "Test answer"
        
        with patch('dspy.ReAct') as mock_react_class:
            mock_react_instance = MagicMock()
            mock_react_instance.return_value = mock_react_result
            mock_react_class.return_value = mock_react_instance
            
            with patch.object(module.format_final_answer_module, 'forward') as mock_format:
                mock_format.return_value = dspy.Prediction(formatted_answer="Formatted answer")
                
                with patch('exo.dspy_modules.vanilla_react_module.BrowserUseAdapter') as mock_browser_class:
                    with patch('exo.dspy_modules.vanilla_react_module.CodeInterpreterConnection') as mock_code_class:
                        mock_browser_class.return_value = mock_browser_adapter
                        mock_code_class.return_value = mock_code_interpreter
                        
                        result = module.forward(
                            task_id="test_001",
                            question="Test question",
                            context="Test context",
                            level=1,
                            number_of_steps=2,
                        )
                        
                        # Verify cleanup was called
                        assert result.answer == "Formatted answer"
                        mock_code_interpreter.close.assert_called_once()
    
    def test_resource_cleanup_on_react_exception(self, mock_vanilla_react_module):
        """Verify cleanup happens even when dspy.ReAct raises exception."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        with patch('dspy.ReAct') as mock_react_class:
            mock_react_instance = MagicMock()
            mock_react_instance.side_effect = Exception("ReAct failed")
            mock_react_class.return_value = mock_react_instance
            
            with patch('exo.dspy_modules.vanilla_react_module.BrowserUseAdapter') as mock_browser_class:
                with patch('exo.dspy_modules.vanilla_react_module.CodeInterpreterConnection') as mock_code_class:
                    mock_browser_class.return_value = mock_browser_adapter
                    mock_code_class.return_value = mock_code_interpreter
                    
                    result = module.forward(
                        task_id="test_001",
                        question="Test question",
                        context="Test context",
                        level=1,
                        number_of_steps=2,
                    )
                    
                    # Verify error returned and cleanup still happened
                    assert result.error is not None
                    assert result.answer is None
                    mock_browser_adapter.close.assert_called_once()
                    mock_code_interpreter.close.assert_called_once()
    
    def test_resource_cleanup_on_format_exception(self, mock_vanilla_react_module):
        """Verify cleanup happens when FormatFinalAnswerModule raises exception."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        mock_react_result = MagicMock()
        mock_react_result.answer = "Test answer"
        
        with patch('dspy.ReAct') as mock_react_class:
            mock_react_instance = MagicMock()
            mock_react_instance.return_value = mock_react_result
            mock_react_class.return_value = mock_react_instance
            
            with patch.object(module.format_final_answer_module, 'forward') as mock_format:
                mock_format.side_effect = Exception("Format failed")
                
                with patch('exo.dspy_modules.vanilla_react_module.BrowserUseAdapter') as mock_browser_class:
                    with patch('exo.dspy_modules.vanilla_react_module.CodeInterpreterConnection') as mock_code_class:
                        mock_browser_class.return_value = mock_browser_adapter
                        mock_code_class.return_value = mock_code_interpreter
                        
                        result = module.forward(
                            task_id="test_001",
                            question="Test question",
                            context="Test context",
                            level=1,
                            number_of_steps=2,
                        )
                        
                        # Verify error returned and cleanup still happened
                        assert result.error is not None
                        assert result.answer is None
                        mock_browser_adapter.close.assert_called_once()
                        mock_code_interpreter.close.assert_called_once()


class TestVanillaReActModuleExecutionFlow:
    """Test basic execution flow with mocked dspy.ReAct."""
    
    def test_forward_calls_react_with_correct_params(self, mock_vanilla_react_module):
        """Verify dspy.ReAct is called with correct signature, tools, max_iters."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        mock_react_result = MagicMock()
        mock_react_result.answer = "Raw answer"
        
        with patch('dspy.ReAct') as mock_react_class:
            mock_react_instance = MagicMock()
            mock_react_instance.return_value = mock_react_result
            mock_react_class.return_value = mock_react_instance
            
            with patch.object(module.format_final_answer_module, 'forward') as mock_format:
                mock_format.return_value = dspy.Prediction(formatted_answer="Formatted answer")
                
                with patch('exo.dspy_modules.vanilla_react_module.BrowserUseAdapter') as mock_browser_class:
                    with patch('exo.dspy_modules.vanilla_react_module.CodeInterpreterConnection') as mock_code_class:
                        mock_browser_class.return_value = mock_browser_adapter
                        mock_code_class.return_value = mock_code_interpreter
                        
                        result = module.forward(
                            task_id="test_001",
                            question="Test question",
                            context="Test context",
                            level=1,
                            number_of_steps=2,
                        )
                        
                        # Verify ReAct was called with correct signature
                        mock_react_class.assert_called_once()
                        call_kwargs = mock_react_class.call_args[1]
                        assert call_kwargs["signature"] == VanillaReActInnerSignature
                        assert "tools" in call_kwargs
                        assert "max_iters" in call_kwargs
                        
                        # Verify ReAct instance was called with question and context
                        mock_react_instance.assert_called_once_with(
                            question="Test question",
                            context="Test context",
                        )
    
    def test_forward_calls_format_final_answer_module(self, mock_vanilla_react_module):
        """Verify FormatFinalAnswerModule is called with raw answer."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        mock_react_result = MagicMock()
        mock_react_result.answer = "Raw answer from ReAct"
        
        with patch('dspy.ReAct') as mock_react_class:
            mock_react_instance = MagicMock()
            mock_react_instance.return_value = mock_react_result
            mock_react_class.return_value = mock_react_instance
            
            with patch.object(module.format_final_answer_module, 'forward') as mock_format:
                mock_format.return_value = dspy.Prediction(formatted_answer="Formatted answer")
                
                with patch('exo.dspy_modules.vanilla_react_module.BrowserUseAdapter') as mock_browser_class:
                    with patch('exo.dspy_modules.vanilla_react_module.CodeInterpreterConnection') as mock_code_class:
                        mock_browser_class.return_value = mock_browser_adapter
                        mock_code_class.return_value = mock_code_interpreter
                        
                        result = module.forward(
                            task_id="test_001",
                            question="Test question",
                            context="Test context",
                            level=1,
                            number_of_steps=2,
                        )
                        
                        # Verify format module was called with raw answer
                        mock_format.assert_called_once()
                        # The actual call uses retry_on_adapter_error wrapper, so check via call_args
                        # We'll verify the result instead
                        assert result.answer == "Formatted answer"
    
    def test_forward_returns_prediction_with_answer_and_error(self, mock_vanilla_react_module):
        """Verify return structure has answer and error fields."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        mock_react_result = MagicMock()
        mock_react_result.answer = "Raw answer"
        
        with patch('dspy.ReAct') as mock_react_class:
            mock_react_instance = MagicMock()
            mock_react_instance.return_value = mock_react_result
            mock_react_class.return_value = mock_react_instance
            
            with patch.object(module.format_final_answer_module, 'forward') as mock_format:
                mock_format.return_value = dspy.Prediction(formatted_answer="Formatted answer")
                
                with patch('exo.dspy_modules.vanilla_react_module.BrowserUseAdapter') as mock_browser_class:
                    with patch('exo.dspy_modules.vanilla_react_module.CodeInterpreterConnection') as mock_code_class:
                        mock_browser_class.return_value = mock_browser_adapter
                        mock_code_class.return_value = mock_code_interpreter
                        
                        result = module.forward(
                            task_id="test_001",
                            question="Test question",
                            context="Test context",
                            level=1,
                            number_of_steps=2,
                        )
                        
                        # Verify return structure
                        assert isinstance(result, dspy.Prediction)
                        assert hasattr(result, 'answer')
                        assert hasattr(result, 'error')
                        assert result.answer == "Formatted answer"
                        assert result.error is None
    
    def test_forward_updates_mlflow_trace(self, mock_vanilla_react_module):
        """Verify MLflow trace is updated with task_id."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        mock_react_result = MagicMock()
        mock_react_result.answer = "Raw answer"
        
        with patch('dspy.ReAct') as mock_react_class:
            mock_react_instance = MagicMock()
            mock_react_instance.return_value = mock_react_result
            mock_react_class.return_value = mock_react_instance
            
            with patch.object(module.format_final_answer_module, 'forward') as mock_format:
                mock_format.return_value = dspy.Prediction(formatted_answer="Formatted answer")
                
                with patch('exo.dspy_modules.vanilla_react_module.BrowserUseAdapter') as mock_browser_class:
                    with patch('exo.dspy_modules.vanilla_react_module.CodeInterpreterConnection') as mock_code_class:
                        with patch('mlflow.update_current_trace') as mock_mlflow:
                            mock_browser_class.return_value = mock_browser_adapter
                            mock_code_class.return_value = mock_code_interpreter
                            
                            result = module.forward(
                                task_id="test_001",
                                question="Test question",
                                context="Test context",
                                level=1,
                                number_of_steps=2,
                            )
                            
                            # Verify MLflow was updated
                            mock_mlflow.assert_called_once_with(
                                tags={"task_id": "test_001"}
                            )
                            assert result.answer == "Formatted answer"


class TestVanillaReActModuleDescribeTools:
    """Test vanilla describe tool wrappers."""
    
    def test_vanilla_describe_tools_accept_context_parameter(self, mock_vanilla_react_module):
        """Verify describe tool wrappers accept context parameter (not full agent state)."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        all_tools = module._collect_all_tools(
            browser_use_adapter=mock_browser_adapter,
            code_interpreter=mock_code_interpreter,
        )
        
        # Verify describe tools accept context parameter
        describe_image_tool = all_tools["describe_image"]
        assert "context" in describe_image_tool.args
        assert "url_or_path" in describe_image_tool.args
        
        # Verify context is a string parameter
        assert describe_image_tool.args["context"]["type"] == "string"
    
    def test_vanilla_describe_tools_call_vanilla_module(self, mock_vanilla_react_module):
        """Verify wrapper calls vanilla describe module with context."""
        module = mock_vanilla_react_module
        
        # Mock browser adapter fetch to return a file path
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        # Mock fetch_and_validate_media to return a file path
        with patch('exo.utils.describe_tool_utils.fetch_and_validate_media') as mock_fetch:
            mock_fetch.return_value = "/tmp/test_image.jpg"
            
            # Mock dspy.Image.from_file
            with patch('dspy.Image.from_file') as mock_image_loader:
                mock_image_loader.return_value = "mock_image_object"
                
                mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
                
                all_tools = module._collect_all_tools(
                    browser_use_adapter=mock_browser_adapter,
                    code_interpreter=mock_code_interpreter,
                )
                
                describe_image_tool = all_tools["describe_image"]
                
                # Call the tool with context
                result = describe_image_tool(
                    url_or_path="https://example.com/image.jpg",
                    context="Looking for date in corner",
                )
                
                # Verify vanilla describe module was called with context
                module.describe_image_module._mock.assert_called_once_with(
                    context="Looking for date in corner",
                    image="mock_image_object",
                )
                
                # Verify result is description string
                assert result == "Mock image description"
    
    def test_vanilla_describe_tools_use_shared_utilities(self, mock_vanilla_react_module):
        """Verify media fetching uses shared utilities (fetch_and_validate_media)."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        with patch('exo.utils.describe_tool_utils.fetch_and_validate_media') as mock_fetch:
            mock_fetch.return_value = "/tmp/test_image.jpg"
            
            with patch('dspy.Image.from_file') as mock_image_loader:
                mock_image_loader.return_value = "mock_image_object"
                
                all_tools = module._collect_all_tools(
                    browser_use_adapter=mock_browser_adapter,
                    code_interpreter=mock_code_interpreter,
                )
                
                describe_image_tool = all_tools["describe_image"]
                
                # Call the tool
                describe_image_tool(
                    url_or_path="https://example.com/image.jpg",
                    context="Test context",
                )
                
                # Verify fetch_and_validate_media was called
                mock_fetch.assert_called_once_with(
                    url_or_path="https://example.com/image.jpg",
                    browser_use_adapter=mock_browser_adapter,
                    expected_mime_prefix="image/",
                )
    
    def test_vanilla_describe_tools_all_three_types(self, mock_vanilla_react_module):
        """Verify all three describe tools (image, audio, pdf) have correct signatures."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        all_tools = module._collect_all_tools(
            browser_use_adapter=mock_browser_adapter,
            code_interpreter=mock_code_interpreter,
        )
        
        # Verify all three describe tools exist
        assert "describe_image" in all_tools
        assert "describe_audio" in all_tools
        assert "describe_pdf" in all_tools
        
        # Verify they all accept context parameter
        for tool_name in ["describe_image", "describe_audio", "describe_pdf"]:
            tool = all_tools[tool_name]
            assert "context" in tool.args
            assert "url_or_path" in tool.args
            assert tool.args["context"]["type"] == "string"


class TestVanillaReActModuleErrorHandling:
    """Test error handling."""
    
    def test_error_handling_exceptions_caught(self, mock_vanilla_react_module):
        """Verify exceptions are caught and returned in prediction.error."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        with patch('dspy.ReAct') as mock_react_class:
            mock_react_instance = MagicMock()
            mock_react_instance.side_effect = ValueError("Test error")
            mock_react_class.return_value = mock_react_instance
            
            with patch('exo.dspy_modules.vanilla_react_module.BrowserUseAdapter') as mock_browser_class:
                with patch('exo.dspy_modules.vanilla_react_module.CodeInterpreterConnection') as mock_code_class:
                    mock_browser_class.return_value = mock_browser_adapter
                    mock_code_class.return_value = mock_code_interpreter
                    
                    result = module.forward(
                        task_id="test_001",
                        question="Test question",
                        context="Test context",
                        level=1,
                        number_of_steps=2,
                    )
                    
                    # Verify error is returned
                    assert result.error is not None
                    assert "Test error" in result.error
                    assert result.answer is None
    
    def test_error_handling_cleanup_on_error(self, mock_vanilla_react_module):
        """Verify cleanup still happens on error."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        with patch('dspy.ReAct') as mock_react_class:
            mock_react_instance = MagicMock()
            mock_react_instance.side_effect = Exception("Test error")
            mock_react_class.return_value = mock_react_instance
            
            with patch('exo.dspy_modules.vanilla_react_module.BrowserUseAdapter') as mock_browser_class:
                with patch('exo.dspy_modules.vanilla_react_module.CodeInterpreterConnection') as mock_code_class:
                    mock_browser_class.return_value = mock_browser_adapter
                    mock_code_class.return_value = mock_code_interpreter
                    
                    result = module.forward(
                        task_id="test_001",
                        question="Test question",
                        context="Test context",
                        level=1,
                        number_of_steps=2,
                    )
                    
                    # Verify cleanup was called even on error
                    assert result.error is not None
                    mock_browser_adapter.close.assert_called_once()
                    mock_code_interpreter.close.assert_called_once()
    
    def test_error_handling_answer_none_on_error(self, mock_vanilla_react_module):
        """Verify answer is None when error occurs."""
        module = mock_vanilla_react_module
        
        mock_browser_adapter = MagicMock(spec=BrowserUseAdapter)
        mock_browser_adapter.create_sync_tools.return_value = {}
        
        mock_code_interpreter = MagicMock(spec=CodeInterpreterConnection)
        
        with patch('dspy.ReAct') as mock_react_class:
            mock_react_instance = MagicMock()
            mock_react_instance.side_effect = RuntimeError("Test error")
            mock_react_class.return_value = mock_react_instance
            
            with patch('exo.dspy_modules.vanilla_react_module.BrowserUseAdapter') as mock_browser_class:
                with patch('exo.dspy_modules.vanilla_react_module.CodeInterpreterConnection') as mock_code_class:
                    mock_browser_class.return_value = mock_browser_adapter
                    mock_code_class.return_value = mock_code_interpreter
                    
                    result = module.forward(
                        task_id="test_001",
                        question="Test question",
                        context="Test context",
                        level=1,
                        number_of_steps=2,
                    )
                    
                    # Verify answer is None when error occurs
                    assert result.answer is None
                    assert result.error is not None

