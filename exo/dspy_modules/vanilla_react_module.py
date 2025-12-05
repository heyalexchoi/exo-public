"""
Vanilla ReAct Module for benchmarking against custom TaskAgentModule.

This module wraps dspy.ReAct to provide a baseline comparison with the same
interface as TaskAgentModule but using built-in ReAct instead of custom routing,
reflection, and review logic.

Uses vanilla describe modules (simple query/context interface) instead of complex
describe modules with full agent state (procedural memory, facts, constraints, etc.).
Both use the same infrastructure (BrowserUseAdapter, dspy objects) for fair comparison.
"""
import dspy
from typing import Optional, Dict, Literal, cast
import mlflow
import logging
from math import floor
from exo.tools.web.browser_use_adapter import BrowserUseAdapter
from exo.graphs.code_interpreter import CodeInterpreterConnection
from exo.route_config import create_default_route_config
from exo.models.base import RouteEnum
from exo.utils.dspy_utils import suppress_browser_manager_deepcopy_warnings
from .describe.vanilla_describe import (
    VanillaDescribeImageModule,
    VanillaDescribeAudioModule,
    VanillaDescribePDFModule,
)

logger = logging.getLogger(__name__)

# Suppress harmless warning about shared_browser_manager deep copy during optimization
suppress_browser_manager_deepcopy_warnings()


# instructions adapted from gaia system prompt: https://huggingface.co/spaces/gaia-benchmark/leaderboard
# You are a general AI assistant. I will ask you a question. Report your thoughts, and finish your answer with the following template: FINAL ANSWER: [YOUR FINAL ANSWER]. YOUR FINAL ANSWER should be a number OR as few words as possible OR a comma separated list of numbers and/or strings. If you are asked for a number, don't use comma to write your number neither use units such as $ or percent sign unless specified otherwise. If you are asked for a string, don't use articles, neither abbreviations (e.g. for cities), and write the digits in plain text unless specified otherwise. If you are asked for a comma separated list, apply the above rules depending of whether the element to be put in the list is a number or a string.
class VanillaReActInnerSignature(dspy.Signature):
    """You are a general AI assistant. I will ask you a question. Report your thoughts, and then provide your final answer. YOUR FINAL ANSWER should be a number OR as few words as possible OR a comma separated list of numbers and/or strings. If you are asked for a number, don't use comma to write your number neither use units such as $ or percent sign unless specified otherwise. If you are asked for a string, don't use articles, neither abbreviations (e.g. for cities), and write the digits in plain text unless specified otherwise. If you are asked for a comma separated list, apply the above rules depending of whether the element to be put in the list is a number or a string."""
    question: str = dspy.InputField(description="The question to answer")
    context: str = dspy.InputField(description="The context to use to answer the question")
    answer: str = dspy.OutputField(description="The final answer to the question")


class VanillaReActModule(dspy.Module):
    """
    Vanilla ReAct wrapper using dspy.ReAct for benchmarking.
    
    Uses the same interface as TaskAgentModule but with built-in dspy.ReAct
    instead of custom LangGraph implementation.
    
    Key differences from TaskAgentModule:
    - Uses dspy.ReAct instead of custom LangGraph with routing/reflection
    - All tools available at once (no dynamic routing)
    - No custom reflection or review modules
    - Still uses FormatFinalAnswerModule for consistent output formatting
    """
    
    describe_image_module: VanillaDescribeImageModule
    describe_audio_module: VanillaDescribeAudioModule
    describe_pdf_module: VanillaDescribePDFModule
    
    def __init__(self):
        super().__init__()
        self.describe_image_module = VanillaDescribeImageModule()
        self.describe_audio_module = VanillaDescribeAudioModule()
        self.describe_pdf_module = VanillaDescribePDFModule()
    
    @mlflow.trace(name="VanillaReActModule.forward", span_type="AGENT")
    def forward(
        self,
        task_id: str,
        question: str,
        context: str,
        level: int,
        number_of_steps: int,
    ) -> dspy.Prediction:
        """
        Execute vanilla ReAct on the given task.
        
        Args:
            task_id: The task identifier
            question: The question to answer
            context: Additional context for the question
            level: Difficulty level
            number_of_steps: Number of steps human took to solve
            
        Returns:
            Prediction with answer and error fields
        """
        
        # doubled the limits
        # minimum 5 steps
        # otherwise lets try number of human steps * 2 
        max_iters = max(5 * 2, number_of_steps * 2 * 2)
        # increase by 50% for each level over 1
        max_iters = floor(max_iters * (1.0 + 0.5 * (level - 1)))
        # cap max_iters at 100. got OOM at 120.
        max_iters = min(max_iters, 100)
        
        logger.info(
            f"VanillaReActModule: starting task_id: {task_id}\n"
            f"question: {question}\n"
            f"context: {context}\n"
            f"level: {level}\n"
            f"number_of_steps: {number_of_steps}\n"
            f"max_iters: {max_iters}"
        )

        try:
            mlflow.update_current_trace(
                tags={
                    "task_id": task_id,
                    "level": str(level),
                    "number_of_steps": str(number_of_steps),
                    "max_iters": str(max_iters),
                }
            )
        except Exception as e:
            logger.exception(f"Failed to update current trace with task_id {task_id}: {e}")
        
        # Create fresh browser adapter for this task (isolated browser context)
        browser_use_adapter = BrowserUseAdapter(
            agent_id=f"vanilla_task_{task_id}",
            cookie_file="/app/exo/tools/web/cookies.json",
            temp_dir=f"/app/data/.cache/browser_use_temp/vanilla_{task_id}",
            headless=True,
        )
        
        # Create code interpreter for code execution
        code_interpreter = CodeInterpreterConnection(
            preload_variables={"__name__": "__main__"}
        )
        
        try:
            # Collect all tools from all routes
            all_tools = self._collect_all_tools(
                browser_use_adapter=browser_use_adapter,
                code_interpreter=code_interpreter,
            )
            
            logger.info(f"VanillaReActModule: Collected {len(all_tools)} tools: {list(all_tools.keys())}")
            
            # Create ReAct agent with all tools
            # pyright: ignore[reportArgumentType] - dspy.ReAct accepts string signatures
            react = dspy.ReAct(
                signature=VanillaReActInnerSignature,
                tools=list(all_tools.values()),
                max_iters=max_iters,
            )
            
            # Run ReAct with tracing to capture trajectory output
            # Wrap __call__ method to create nested span capturing inputs/outputs including trajectory
            # Note: Internal ReAct iterations still won't be traced (autolog disabled) to prevent OOM
            react = mlflow.trace(react.__call__, name="dspy.ReAct.forward", span_type="AGENT")
            result = react(
                question=question,
                context=context or "No additional context provided.",
            )
            
            answer = result.answer
            logger.info(f"VanillaReActModule: answer: {answer}")

            # Explicitly delete heavy objects to free memory immediately
            del result  # Contains full trajectory with observations
            del react   # ReAct module instance
            del all_tools
            
            try:
                mlflow.update_current_trace(
                    tags={
                        "task_status": "completed",
                    }
                )
            except Exception as e:
                logger.exception(f"Failed to update current trace ({task_id}) with task_status 'completed': {e}")
            
            return dspy.Prediction(
                answer=answer,
                error=None,
            )
            
        except Exception as e:
            logger.exception(f"VanillaReActModule: Error in vanilla react: {e}")

            try:
                mlflow.update_current_trace(
                    tags={
                        "task_status": "failed",
                    }
                )
            except Exception as e:
                logger.exception(f"Failed to update current trace ({task_id}) with task_status 'failed': {e}")

            return dspy.Prediction(
                answer=None,
                error=str(e),
            )
        finally:
            # Cleanup resources
            try:
                browser_use_adapter.close()
                logger.info("VanillaReActModule: Closed browser adapter")
                del browser_use_adapter
            except Exception as cleanup_error:
                logger.error(
                    f"VanillaReActModule: Error closing browser: {cleanup_error}",
                    exc_info=True
                )
            
            try:
                code_interpreter.close()
                logger.info("VanillaReActModule: Closed code interpreter")
                del code_interpreter
            except Exception as cleanup_error:
                logger.error(
                    f"VanillaReActModule: Error closing code interpreter: {cleanup_error}",
                    exc_info=True
                )
            
            # Force garbage collection to free memory immediately
            import gc
            gc.collect()
            logger.info("VanillaReActModule: Garbage collection complete")
    
    def _collect_all_tools(
        self,
        browser_use_adapter: BrowserUseAdapter,
        code_interpreter: CodeInterpreterConnection,
    ) -> Dict[str, dspy.Tool]:
        """
        Collect all tools from all routes into a single flat dictionary.
        
        Replaces placeholder browser tools with real implementations,
        injects runtime code_execute function, and creates describe tool wrappers
        with context parameter (agent decides what to pass per call).
        
        Args:
            browser_use_adapter: Browser adapter instance for browser tools
            code_interpreter: Code interpreter for code execution
            
        Returns:
            Dictionary mapping tool names to dspy.Tool objects
        """
        # Get default route configuration
        routes_config = create_default_route_config()
        
        # Start with empty tool map
        all_tools: Dict[str, dspy.Tool] = {}
        
        # Get real browser tools
        real_browser_tools = browser_use_adapter.create_sync_tools()
        
        # Create code_execute function backed by code_interpreter
        def code_execute(code: str) -> str:
            """Execute Python code and return output logs."""
            _, logs, _ = code_interpreter.sync_execute_code(code)
            return logs
        
        # Wrap code_execute as dspy.Tool (copy schema from placeholder)
        from exo.tools import AVAILABLE_TOOLS
        code_execute_placeholder = AVAILABLE_TOOLS["code_execute"]
        code_execute_tool = dspy.Tool(
            code_execute,
            name="code_execute",
            desc=code_execute_placeholder.desc,
            args=code_execute_placeholder.args,
            arg_types=code_execute_placeholder.arg_types,
        )
        
        # Create describe tool wrappers using vanilla describe modules
        # Agent decides what context to pass per tool call
        describe_tools = self._create_describe_tools_vanilla(
            browser_use_adapter=browser_use_adapter,
        )
        
        # Collect tools from each route
        for route, route_config in routes_config.items():
            route_tools = route_config.tool_map
            
            for tool_name, tool in route_tools.items():
                # Skip if already added (handle duplicates like describe_pdf)
                if tool_name in all_tools:
                    continue
                
                # Replace placeholder browser tools with real implementations
                if route == RouteEnum.BROWSER_USE and tool_name in real_browser_tools:
                    all_tools[tool_name] = real_browser_tools[tool_name]
                # Replace placeholder code_execute with real implementation
                elif route == RouteEnum.CODE and tool_name == "code_execute":
                    all_tools[tool_name] = code_execute_tool
                # Replace describe tools with vanilla wrappers
                elif tool_name in describe_tools:
                    all_tools[tool_name] = describe_tools[tool_name]
                # Use tool as-is for other routes
                else:
                    all_tools[tool_name] = tool
        
        return all_tools
    
    def _create_describe_tools_vanilla(
        self,
        browser_use_adapter: BrowserUseAdapter,
    ) -> Dict[str, dspy.Tool]:
        """
        Create describe tool wrappers using vanilla describe modules.
        
        Uses shared media fetching utilities and vanilla describe modules.
        The agent calls tools with whatever context it wants per invocation.
        
        Args:
            browser_use_adapter: Browser adapter for fetching media
            
        Returns:
            Dictionary of describe tool name -> dspy.Tool
        """
        from exo.utils.describe_tool_utils import fetch_and_validate_media, get_expected_mime_prefix
        
        def create_describe_wrapper(
            tool_name: Literal["describe_image", "describe_audio", "describe_pdf"]
        ):
            """Create a wrapper function for a describe tool using vanilla modules."""
            expected_mime_prefix = get_expected_mime_prefix(tool_name)
            
            def describe_wrapper(url_or_path: str, context: str) -> str:
                """
                Fetch media and describe using vanilla module.
                
                Args:
                    url_or_path: URL or local path to media file
                    context: Agent context - whatever the agent decides to pass
                """
                # Fetch and validate media using shared helper
                file_path = fetch_and_validate_media(
                    url_or_path=url_or_path,
                    browser_use_adapter=browser_use_adapter,
                    expected_mime_prefix=expected_mime_prefix,
                )
                
                # Load media and call vanilla describe module
                if tool_name == "describe_image":
                    media_input = dspy.Image.from_file(file_path)
                    prediction = self.describe_image_module(
                        context=context,
                        image=media_input,
                    )
                elif tool_name == "describe_audio":
                    media_input = dspy.Audio.from_file(file_path)
                    prediction = self.describe_audio_module(
                        context=context,
                        audio=media_input,
                    )
                elif tool_name == "describe_pdf":
                    media_input = dspy.Image.from_file(file_path)  # PDFs handled as images
                    prediction = self.describe_pdf_module(
                        context=context,
                        pdf=media_input,
                    )
                else:
                    raise ValueError(f"Unknown describe tool: {tool_name}")
                
                return str(prediction.description)
            
            return describe_wrapper
        
        # Create wrappers for all describe tools with context parameter
        describe_tools: Dict[str, dspy.Tool] = {}
        for tool_name in ["describe_image", "describe_audio", "describe_pdf"]:
            tool_name_typed = cast(
                Literal["describe_image", "describe_audio", "describe_pdf"], 
                tool_name
            )
            wrapper = create_describe_wrapper(tool_name_typed)
            
            # Create tool with context parameter in schema
            describe_tools[tool_name] = dspy.Tool(
                wrapper,
                name=tool_name,
                desc=f"Describe {tool_name.replace('describe_', '')} with agent-provided context",
                args={
                    "url_or_path": {
                        "type": "string",
                        "description": "URL or local path to the media file"
                    },
                    "context": {
                        "type": "string",
                        "description": "Agent context about what you're trying to accomplish"
                    }
                },
                arg_types={"url_or_path": str, "context": str}
            )
        
        return describe_tools

