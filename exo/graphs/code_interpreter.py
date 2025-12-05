"""Code interpreter module for executing Python code in Lang Graph nodes."""
import logging
import re
from typing import Dict, Any, Tuple, List, Optional
import asyncio
import concurrent.futures    
from smolagents import LocalPythonExecutor
from smolagents.local_python_executor import InterpreterError, BASE_PYTHON_TOOLS
from exo.tools import AUTHORIZED_IMPORTS
from exo.constants import MAX_PRINT_CHARS
import mlflow

# Remove unwanted math functions from BASE_PYTHON_TOOLS. agent has no way of expecting these variables to be reserved. can still be accessed via math module.
MATH_FUNCTIONS_TO_REMOVE = [
    "ceil", "floor", "log", "exp", "sin", "cos", "tan", 
    "asin", "acos", "atan", "atan2", "degrees", "radians", "sqrt"
]

# Filter out math functions while preserving other tools
for func_name in MATH_FUNCTIONS_TO_REMOVE:
    BASE_PYTHON_TOOLS.pop(func_name, None)


logger = logging.getLogger(__name__)

# very noisy logs
logging.getLogger('smolagents.local_python_executor').setLevel(logging.WARNING)  # or logging.ERROR

# Helper function for log truncation
def _truncate_logs(logs: str, limit: int) -> str:
    """Truncates logs if they exceed the character limit and adds a notice."""
    original_len = len(logs)
    if original_len > limit:
        truncation_notice = (
            f"[NOTICE: Code output truncated to {limit} characters. "
            f"Original length: {original_len}.]\n"
        )
        return truncation_notice + logs[:limit] + '...'
    return logs

def _execute_code_in_mlflow_run(executor: LocalPythonExecutor, code: str, run_id: Optional[str] = None) -> tuple[Any, str, bool]: # type: ignore
    """Execute code in thread with optional MLflow context restoration."""
    if run_id:
        # We inject run_id in to "resume" the run in new thread.
        with mlflow.start_run(run_id=run_id):
            result = executor(code)
            return result           
    else:
        # No context to restore
        result = executor(code)
        return result

def extract_code_from_message(message_content: str) -> Tuple[str, bool]:
    """
    Extract all Python code from a message content and combine them.
    Extracts code from Python-annotated blocks and generic code blocks.
    Returns the combined extracted code and a boolean indicating if any code was found.
    
    Args:
        message_content: The content of the message to extract code from
        
    Returns:
        tuple: (combined_extracted_code, is_code_found)
    """
    # Look for code blocks with Python syntax highlighting (handles extra spaces after 'python')
    python_pattern = r"```python\s*\n(.*?)\n```"
    python_matches = re.findall(python_pattern, message_content, re.DOTALL)
    
    # Look for generic code blocks (without any language annotation)
    generic_pattern = r"```(?![\w]+)\n(.*?)\n```"
    generic_matches = re.findall(generic_pattern, message_content, re.DOTALL)
    
    # Combine all code blocks
    all_code_blocks = python_matches + generic_matches
    
    if all_code_blocks:
        # Join all code blocks with newlines between them
        combined_code = "\n\n".join(all_code_blocks)
        return combined_code, True
    
    return "", False

class CodeInterpreterConnection:
    """
    A class to manage the connection between the React agent and the Python executor.
    """
    def __init__(self, preload_variables=None):
        self.executor = LocalPythonExecutor(additional_authorized_imports=AUTHORIZED_IMPORTS)
        self.executor.send_tools({
            "open": open,  # pyright: ignore[reportArgumentType]
            "repr": repr,  # pyright: ignore[reportArgumentType]
            "exit": exit,
        }) # basic set up for built ins. can be overriden later.
        self.thread_pool_executor = concurrent.futures.ThreadPoolExecutor(
            thread_name_prefix="ExoCodeInterpreter"
        )
        if preload_variables:
            self.executor.send_variables(preload_variables)

    def __getattribute__(self, name):
        try:
            # First try to get the attribute from this class
            return super().__getattribute__(name)
        except AttributeError:
            # If not found, forward to the model
            return getattr(object.__getattribute__(self, 'executor'), name)

    def send_variables(self, variables: dict):
        self.executor.send_variables(variables)

    async def execute_code(self, code: str) -> Tuple[Any, str, bool]:
        """
        Execute Python code using the executor.
        Catches exceptions and returns in logs with any log outputs captured before exception.
        Truncates logs if they exceed MAX_PRINT_CHARS.
        Dispatches to a thread pool to avoid blocking the main thread.

        Args:
            code: The Python code to execute

        Returns:
            tuple: (output, logs, is_final_answer)
        """
        loop = asyncio.get_running_loop()
        executor = self.thread_pool_executor

        # Capture MLflow context for propagation to thread
        current_run = mlflow.active_run()
        run_id = current_run.info.run_id if current_run else None

        # Execute the core logic in thread pool to avoid blocking
        return await loop.run_in_executor(
            executor,
            self._execute_code_core,
            code,
            run_id
        )
        
    def _execute_code_core(self, code: str, run_id: Optional[str] = None) -> Tuple[Any, str, bool]:
        """
        Core synchronous code execution logic shared by both sync and async methods.
        
        Args:
            code: The Python code to execute
            run_id: Optional MLflow run ID for context restoration
            
        Returns:
            tuple: (output, logs, is_final_answer)
        """
        try:
            output, logs, is_final_answer = _execute_code_in_mlflow_run(
                self.executor, code, run_id
            )
            logs = _truncate_logs(logs, MAX_PRINT_CHARS)
            return output, logs, is_final_answer
        except InterpreterError as e:
            logger.exception(f"CodeInterpreterConnection:InterpreterError executing code: {e}")
            logs = str(e)
            logs = _truncate_logs(logs, MAX_PRINT_CHARS)
            return None, logs, False
        except SystemExit as e:
            logger.info(f"CodeInterpreterConnection:SystemExit caught executing code: {e}")
            # Get any print outputs from before exception
            execution_logs = self.executor.state.get("_print_outputs")
            exit_msg = f"Code used sys.exit({e.code}). This is unnecessary in code execution - code completes automatically when finished."
    
            if execution_logs:
                logs = f"{execution_logs}\n{exit_msg}"  # Combine prints and error
            else:
                logs = exit_msg
            logs = _truncate_logs(logs, MAX_PRINT_CHARS)
            return None, logs, False
        except Exception as e:
            logger.exception(f"CodeInterpreterConnection:Exception executing code: {e}")
            # Get any print outputs from before exception
            execution_logs = self.executor.state.get("_print_outputs")
            if execution_logs:
                logs = f"{execution_logs}\n{e}"  # Combine prints and error
            else:
                logs = str(e)
            logs = _truncate_logs(logs, MAX_PRINT_CHARS)
            return None, logs, False

    def sync_execute_code(self, code: str, timeout: Optional[float] = 10.0) -> Tuple[Any, str, bool]:
        """
        Synchronous wrapper for execute_code that has no asyncio benefits.
        Intended for execution of mostly mock tools in eval/optimization environment.
        
        Args:
            code: The Python code to execute
            timeout: Optional timeout in seconds for code execution. Defaults to 10 seconds.
            
        Returns:
            tuple: (output, logs, is_final_answer)
        """
        if timeout is None:
            # For sync execution, no need to propagate context since we're in same thread
            # MLflow context is already available if active
            return self._execute_code_core(code, run_id=None)
        
        # Execute with timeout using the existing thread pool for consistency
        future = self.thread_pool_executor.submit(self._execute_code_core, code, None)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            # Attempt to cancel the future (only succeeds if task hasn't started yet)
            cancelled = future.cancel()
            if not cancelled:
                # Task is already running - can't stop it safely in Python threads
                # It will continue running until completion or program exit
                logger.warning(
                    f"Code execution timed out after {timeout}s and could not be cancelled. "
                    "Task will continue running in background."
                )
            
            execution_logs = self.executor.state.get("_print_outputs")
            timeout_msg = f"Code execution timed out after {timeout} seconds"
            logger.warning(f"CodeInterpreterConnection: {timeout_msg}")
            if execution_logs:
                logs = f"{execution_logs}\n{timeout_msg}"
            else:
                logs = timeout_msg
            return None, logs, False

    def load_selected_tools(self, available_tools: Dict[str, Any], tool_names: Optional[List[str]] = None):
        """
        Load selected tools from available tools.
        
        Args:
            available_tools: Dictionary of all available tools
            tool_names: List of tool names to load. If None, loads all available tools.
        """
        if tool_names is None:
            # Load all available tools by default
            tool_names = list(available_tools.keys())
        
        selected_tools = {}
        for name in tool_names:
            if name in available_tools:
                # The smolagents executor can only handle synchronous tools
                tool = available_tools[name]
                if not is_async_function(tool):
                    selected_tools[name] = tool
                else:
                    logger.warning(f"Skipped async tool {name} - Python executor supports only sync tools")
            else:
                logger.warning(f"Tool {name} not found in available tools")
        
        self.executor.send_tools(selected_tools)

    def close(self):
        """Shuts down the thread pool executor without waiting for stuck tasks.
        
        Since code execution work is non-critical and Python threads cannot be 
        forcefully terminated, we don't wait for stuck/timed-out tasks. They will
        be automatically cleaned up when the process exits.
        """
        logger.info("Shutting down CodeInterpreterConnection thread pool executor...")
        # Don't wait for tasks - prevents hanging on stuck code execution
        # cancel_futures=True cancels any pending (not yet started) tasks
        self.thread_pool_executor.shutdown(wait=False, cancel_futures=True) 
        logger.info("CodeInterpreterConnection thread pool executor shut down.")

def is_async_function(tool) -> bool:
    """Check if a tool is an async function."""
    import inspect
    return inspect.iscoroutinefunction(tool) or getattr(tool, "_is_coroutine", False)
