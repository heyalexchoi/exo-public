import pytest
import os
import sys
import json
from pathlib import Path
from unittest.mock import patch, MagicMock, AsyncMock, Mock
from exo.models import ReActAgentState
from exo.models.signatures import ReflectionStepSignature, DomainRouteSignature, ActionSignature, FinalAnswerReviewStepSignature
from langchain_core.messages import AIMessageChunk, AIMessage, HumanMessage, ToolMessage
from exo.graphs.react_agent import ReActAgent
from typing import List, Iterator, Optional, Union, Callable, TypeVar, Type, Dict, Any
from pytest import MonkeyPatch
from exo.tools.web.browser_use_adapter import BrowserUseAdapter

from exo.route_config import RouteEnum

import dspy

# Add the root directory to the Python path
sys.path.insert(0, str(Path(__file__).parent.parent))


def _is_integration_selected(pytestconfig) -> bool:
    expr = pytestconfig.getoption("-m") or ""
    return "integration" in expr and "not integration" not in expr


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment(pytestconfig):
    """Set up the test environment."""
    # If running live-fire integration tests, bypass safety patches and prevent DB access
    if _is_integration_selected(pytestconfig):
        os.environ.pop("POSTGRES_URI", None)
        yield
        return
    if "POSTGRES_URI" in os.environ:
        pytest.fail("Tests running with real POSTGRES_URI environment variable! Make sure you're running in docker-compose.test.yml")
    if "OPENROUTER_API_KEY" in os.environ:
        pytest.fail("Tests running with real OPENROUTER_API_KEY environment variable! Make sure you're running in docker-compose.test.yml")

    original_env = dict(os.environ)
    
    # Patch keys globally for safety, even if models are mocked per-test
    patches = [
        patch('exo.model_utils.get_openrouter_key', return_value="fake-test-key"),
        patch('exo.model_utils.get_google_api_key', return_value="fake-test-key"),
    ]
    
    # CRITICAL: Prevent any real DSPy LM calls globally
    def raise_on_real_lm_call(*args, **kwargs):
        raise RuntimeError(
            "BLOCKED: Real DSPy LM call detected during testing! "
            "All module / LM calls should be mocked. Check your test setup."
        )
    
    # Patch DSPy LM creation to prevent real calls
    dspy_patches = [
        patch('dspy.LM.__new__', side_effect=raise_on_real_lm_call),
        patch('dspy.LM.__init__', side_effect=raise_on_real_lm_call),
        patch('dspy.LM.forward', side_effect=raise_on_real_lm_call),
        patch('dspy.LM.aforward', side_effect=raise_on_real_lm_call),
    ]
    
    for p in patches + dspy_patches:
        p.start()

    yield

    for p in patches + dspy_patches:
        p.stop()
    os.environ.clear()
    os.environ.update(original_env)

# --- DSPy Signature to LM Response Helper ---

# def signature_to_lm_response(signature_instance) -> str:
#     """
#     Convert a DSPy signature instance's output fields to the string format that DSPy expects from LMs.
    
#     This helper function extracts the output field values from a signature instance and formats them
#     as a string that matches what DSPy ChatAdapter expects to receive from language models.
    
#     Args:
#         signature_instance: An instance of a DSPy signature with populated output fields
        
#     Returns:
#         A formatted string containing the output field values in DSPy's expected format
        
#     Example:
#         mock_signature = MagicMock()
#         mock_signature.subtask = "Calculate 2+2"
#         mock_signature.facts = ["Query asks for 2+2"]
#         # ... set other output fields ...
        
#         lm_response = signature_to_lm_response(mock_signature)
#         # Use lm_response to set mock LM responses
#     """
#     from dspy.adapters.chat_adapter import ChatAdapter
    
#     # Get the signature class to access output_fields
#     signature_class = signature_instance.__class__
#     if not hasattr(signature_class, 'output_fields'):
#         raise ValueError(f"Signature class {signature_class.__name__} does not have output_fields")
    
#     # Extract output field values from the signature instance
#     outputs = {}
#     for field_name in signature_class.output_fields.keys():
#         if hasattr(signature_instance, field_name):
#             outputs[field_name] = getattr(signature_instance, field_name)
    
#     # Use DSPy's ChatAdapter to format the response properly
#     adapter = ChatAdapter()
#     formatted_response = adapter.format_assistant_message_content(
#         signature=signature_class,
#         outputs=outputs
#     )
    
#     # Add the completion marker as expected by ChatAdapter
#     return f"{formatted_response}\n\n[[ ## completed ## ]]"

# # --- DSPy Mock Helper Classes (defined before fixtures that use them) ---

# # Mock DSPy LM Helper (inherits from BaseLM to pass isinstance checks)
# class MockResponse:
#     """Mock response object that mimics the structure DSPy expects"""
#     def __init__(self, content: str):
#         self.choices = [MockChoice(content)]
#         self.usage = MockUsage()
#         self.model = "mock/model"  # DSPy expects this attribute

# class MockChoice:
#     """Mock choice object with message attribute"""
#     def __init__(self, content: str):
#         self.message = MockMessage(content)
#         self.finish_reason = "stop"

# class MockMessage:
#     """Mock message object with content attribute"""
#     def __init__(self, content: str):
#         self.content = content
#         self.role = "assistant"

# class MockUsage(dict):
#     """Mock usage object that can be converted to dict"""
#     def __init__(self):
#         super().__init__({
#             'prompt_tokens': 10,
#             'completion_tokens': 20,
#             'total_tokens': 30
#         })
#         self.prompt_tokens = 10
#         self.completion_tokens = 20
#         self.total_tokens = 30

# class MockDSPyLM(dspy.LM):
#     """A mock DSPy LM that inherits from BaseLM for proper isinstance checks"""
    
#     def __init__(self, responses: List[str], model: str = "mock/model"):
#         super().__init__(model=model)
#         self.responses = responses
#         self.call_count = 0
        
#     def _get_next_response(self) -> MockResponse:
#         """Get the next mock response with proper object structure"""
#         if self.call_count >= len(self.responses):
#             response_text = self.responses[-1] if self.responses else "Mock response"
#         else:
#             response_text = self.responses[self.call_count]
        
#         self.call_count += 1
        
#         # Return object with the structure DSPy expects
#         return MockResponse(response_text)
        
#     async def aforward(self, prompt: Optional[str] = None, messages: Optional[List[Dict[str, str]]] = None, **kwargs) -> MockResponse:
#         """Async forward method that returns mock response objects"""
#         return self._get_next_response()
        
#     def forward(self, prompt: Optional[str] = None, messages: Optional[List[Dict[str, str]]] = None, **kwargs) -> MockResponse:
#         """Sync forward method that returns mock response objects"""
#         return self._get_next_response()

# class MockDSPyLMHelper:
#     """Helper for creating mock DSPy LM instances"""
    
#     def __init__(self):
#         self.mocks: Dict[str, MockDSPyLM] = {}
    
#     def create_mock_lm(self, responses: List[str], model_name: str = "mock/model") -> MockDSPyLM:
#         """Create a mock DSPy LM with specified responses"""
#         mock_lm = MockDSPyLM(responses=responses, model=model_name)
#         self.mocks[model_name] = mock_lm
#         return mock_lm
    
#     def get_mock_lm(self, model_name: str) -> Optional[MockDSPyLM]:
#         """Get an existing mock LM by name"""
#         return self.mocks.get(model_name)


# class MockDSPyModuleHelper:
#     """
#     Manages mock DSPy modules (like Predict modules) that use signatures.
    
#     This helper mocks the module.acall() method to return signature instances with
#     pre-configured outputs for the various DSPy signatures in signatures.py.
#     """
#     def __init__(self, module_mock: MagicMock):
#         self._module_mock = module_mock
#         self._signature_responses = {}

#     def set_signature_response(self, signature_class: type, response_data: dict):
#         """
#         Set a mock response for a specific signature class.
        
#         Args:
#             signature_class: The DSPy signature class (e.g., ReflectionStepSignature)
#             response_data: Dict with the output field values (e.g., {'subtask': 'Calculate 2+2', 'facts': [...]})
#         """
#         self._signature_responses[signature_class.__name__] = response_data

#     async def _mock_acall_impl(self, *args, **kwargs):
#         """Mock implementation for module.acall()"""
#         # Create a mock signature instance
#         mock_signature = MagicMock()
        
#         # Try to infer which signature this is based on the module or context
#         # For now, we'll use a simple approach - you can make this more sophisticated
#         # based on your testing needs
        
#         # Set attributes on the mock signature based on configured responses
#         for signature_name, response_data in self._signature_responses.items():
#             for field_name, field_value in response_data.items():
#                 setattr(mock_signature, field_name, field_value)
        
#         return mock_signature

#     def get_mock(self) -> MagicMock:
#         """Returns the mock module instance."""
#         self._module_mock.acall = AsyncMock(side_effect=self._mock_acall_impl)
#         self._module_mock.set_lm = MagicMock()  # Mock the set_lm method
#         return self._module_mock




# --- DSPy Signature Fixtures ---

@pytest.fixture
def mock_reflection():
    """Fixture that provides a mock ReflectionStepSignature instance"""
    from exo.models.base import ToolCall, HistoryItem
    
    return ReflectionStepSignature(
        # Required input fields - correct format
        query="Test query",
        context="Test context", 
        history=[],
        previous_observation_summary=None,
        procedural_memory=["Test procedural memory item"],
        previous_facts=None,
        previous_constraints=None,
        previous_open_questions=None,
        previous_assumptions=None,
        previous_working_plan=None,
        previous_action_description=None,
        previous_action_justification=None,
        previous_action=ToolCall(name="test_action", arguments={}),
        latest_observation="Test observation",
        
        # Output fields - correct format
        observation_summary="Test observation summary",
        procedural_memory_update="Test procedural memory update",
        facts=["Test fact 1", "Test fact 2"],
        constraints=["Test constraint 1"],
        open_questions=["Test question 1"],
        assumptions=["Test assumption 1"]
    )

@pytest.fixture
def mock_code_execute_tool():
    """Fixture that provides a mock code_execute tool"""
    return dspy.Tool(
        func=lambda code: "fake code output",
        name="code_execute",
        desc="Execute code"
    )

@pytest.fixture
def mock_final_answer_tool():
    """Fixture that provides a mock final_answer tool"""
    return dspy.Tool(
        func=lambda answer: "fake final answer",
        name="final_answer",
        desc="Provide final answer"
    )

@pytest.fixture
def mock_action():
    """Fixture that provides a mock ActionSignature instance (consolidated action)"""
    return ActionSignature(
        # Required input fields - placeholder data
        query="Test query",
        context="Test context",
        available_functions=[{
            "name": "code_execute",
            "description": "Execute Python code",
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}
        }],
        history=[],
        previous_working_plan=None,
        previous_action_description=None,
        previous_action_justification=None,
        previous_function_name=None,
        previous_arguments=None,
        latest_observation="Test observation",
        observation_summary="Test summary",
        procedural_memory=["Test memory"],
        facts=["Test fact"],
        constraints=[],
        open_questions=[],
        assumptions=[],
        route_rationale="Test route rationale",

        # Output fields (consolidated: planning + tool call)
        working_plan="Test working plan",
        action_description="Print hello world",
        action_justification="Test justification",
        function_name="code_execute",
        arguments={"code": "print('hello world')"}
    )

# @pytest.fixture
# def mock_action_tool_call():
#     """Fixture that provides a mock ActionToolCallSignature instance"""
#     return ActionToolCallSignature(
#         # Required input fields - placeholder data
#         available_functions=[{
#             "name": "final_answer",
#             "description": "Test function",
#             "parameters": {"type": "object", "properties": {}},
#         },
#         ],
#         previous_function_name=None,
#         previous_arguments=None,
#         latest_observation="Test observation",
#         observation_summary="Test summary",
#         procedural_memory=["Test memory"],
#         action_description="Test action description",
#         action_justification="Test justification",
#         planner_selected_function="code_execute",
#         # Output fields - test data
#         function_name="code_execute",
#         arguments={"code": "print(2+2)"}
#     )

@pytest.fixture
def mock_review():
    """Fixture that provides a mock FinalAnswerReviewStepSignature instance"""
    return FinalAnswerReviewStepSignature(
        # Required input fields - correct format  
        proposed_final_answer="Test answer string",  # Should be str, not AgentAnswer
        query="Test query",
        context="Test context",
        history=[],
        # Output fields - test data
        approved=True,
        explanation="Good job"
    )

@pytest.fixture
def mock_domain_router(mock_routes_config):
    """Fixture that provides a mock DomainRouteSignature instance"""
    return DomainRouteSignature(
        # Required input fields - correct format
        query="Test query",
        context="Test context",
        available_routes=[{
            "route": route_config.route.value,
            "functions": list(route_config.tool_map.keys())
        } for route_config in mock_routes_config.values()],
        history=[],
        previous_working_plan=None,
        previous_route=None,
        previous_route_rationale=None,
        latest_observation="Test observation",
        observation_summary="Test summary",
        procedural_memory=["Test memory"],
        facts=["Test fact"],
        constraints=[],
        open_questions=[],
        assumptions=[],
        # Output fields - test data
        working_plan="Test working plan",
        route=RouteEnum.CODE.value,
        route_rationale="Need to execute code"
    )

# --- Keep other existing fixtures (supervisor_state, initial_supervisor_state) ---

# @pytest.fixture
# def supervisor_state():
#     """
#     Fixture that provides a standard SupervisorState object for testing WITH SOME RESULTS POPULATED.

#     Returns:
#         SupervisorState: A pre-configured SupervisorState instance with test data
#     """
#     return SupervisorState(
#         task=Task(
#             question="What is the population of the capital of France?",
#             context="We need to find information about European capitals."
#         ),
        
#         operations_graph={
#             "1": SubquestionNode(
#                 id="1",
#                 subquestion="What is the capital of France?",
#                 dependencies=[]
#             ),
#             "2": SubquestionNode(
#                 id="2",
#                 subquestion="What is the population of the answer to 1?",
#                 dependencies=["1"]
#             )
#         },
#         react_agents_state={},
#         results={
#             "1": AgentAnswer( # Pre-populated result for node 1
#                 answer="The capital of France is Paris.",
#                 additional_info="Found via search.",
#                 critical_error=None,
#             )
#         },
#         final_answer=None,
#         completed_nodes=[],
#     )

# @pytest.fixture
# def initial_supervisor_state() -> SupervisorState:
#     """
#     Provides a clean, initial SupervisorState with only the task defined.
#     """
#     return SupervisorState(
#         task=Task(
#             question="What is 2+2?",
#             context="A simple arithmetic question."
#         ),
        
#         operations_graph={},
#         react_agents_state={},
#         results={},
#         final_answer=None,
#         completed_nodes=[],
        
#     )

# def create_mock_react_agent_graph(expected_answer, reflection: ReflectionStepSignature):
#     """
#     Factory function to create mock react agent graphs for supervisor tests.
    
#     Args:
#         expected_answer: The answer the mock should return
#         reflection: Optional reflection object to include in history (use mock_reflection fixture)
        
#     Returns:
#         tuple: (mock_graph, mock_build_function) ready for monkeypatching
#     """
#     from unittest.mock import AsyncMock
       
    
#     async def mock_react_agent_graph(state, config=None):
#         """Mock react agent that returns expected results without calling any LLMs"""
        
        
#         return {
#             "final_answer": final_answer,
#             "reflections_history": [reflection],
#             "actions_history": [],
#             "observations_history": ["Mock observation"],
#             "reviews_history": [],
#             "final_answer_review": {"approved": True, "explanation": "Mock review"}
#         }
    
#     mock_graph = AsyncMock()
#     mock_graph.ainvoke.side_effect = mock_react_agent_graph
    
#     async def mock_build_react_agent_node(*args, **kwargs):
#         return mock_graph
        
#     return mock_graph, mock_build_react_agent_node


# In your test file or test utils
def create_prediction_from_signature(signature_instance: dspy.Signature, signature_class: type[dspy.Signature]) -> dspy.Prediction:
    """
    Create a dspy.Prediction from a signature instance for testing.
    
    This helper allows tests to:
    1. Create properly typed signature objects for clarity and type safety
    2. Convert them to mock Prediction objects that behave like real dspy module outputs
    3. Have consistent mocking across all tests
    
    Args:
        signature_instance: An instance of a dspy.Signature subclass
        
    Returns:
        dspy.Prediction
        
    Example:
        # Create typed signature for clarity
        reflection = ReflectionStepSignature(
            query="test",
            context="test", 
            # ... other required fields
            observation_summary="test summary",
            facts=["fact1"]
        )
        
        # Convert to mock prediction
        prediction = create_prediction_from_signature(reflection)
    """
    # Convert signature to dict (using model_dump to get all fields)
    signature_dict = signature_instance.model_dump(include=set(signature_class.output_fields.keys()))
    
    return dspy.Prediction(**signature_dict)


class MockDspyModule(dspy.Module):
    """A mock dspy.Module that delegates to MagicMock for testing"""

    def __init__(self, *args, **kwargs):
        super().__init__()
        # Use composition instead of inheritance
        self._mock = MagicMock(*args, **kwargs)
        # Set up common dspy.Module methods to delegate to mock
        self.acall = self._mock
        self.set_lm = MagicMock()

    def forward(self, **kwargs):
        # Delegate to the mock for compatibility
        return self._mock(**kwargs)

    def __getattr__(self, name):
        # Delegate any other attribute access to the mock
        return getattr(self._mock, name)

    def get_lm(self):
        return self._mock.get_lm()



def create_mock_routes_config(mock_action_module):
    """Create a mock routes_config with all action modules mocked to prevent real LLM calls"""
    from exo.route_config import ReactAgentModuleRouteConfig, create_default_route_config
    
    # swap out all tools' func with noop func except code execute and final answer
    # keeps signatures, validation, etc
    mock_routes_config = create_default_route_config()
    for route, config in mock_routes_config.items():
        tool_map = config.tool_map
        for tool_name, tool in tool_map.items():            
            def tool_fn(*args, **kwargs):
                pass
            if tool_name not in ['final_answer', 'code_execute']:
                tool_map[tool_name] = dspy.Tool(
                    func=tool_fn,
                    name=tool_name,
                    desc=tool.desc,
                    args=tool.args,
                    arg_types=tool.arg_types,
                )
        config.action_module = mock_action_module  # Consolidated action module
    
    return mock_routes_config


@pytest.fixture
def mock_routes_config(mock_action_module):
    """Fixture that creates mock routes_config with all action modules mocked"""
    return create_mock_routes_config(mock_action_module)


# Mock module fixtures that return predictions from signature fixtures
@pytest.fixture
def mock_reflection_module(mock_reflection):
    """Mock reflection module that returns prediction from mock_reflection fixture"""
    from tests.conftest import create_prediction_from_signature
    from exo.models.signatures import ReflectionStepSignature

    pred = create_prediction_from_signature(mock_reflection, ReflectionStepSignature)
    mock_module = MockDspyModule()
    mock_module._mock.return_value = pred  # Set the internal mock's return value
    return mock_module


@pytest.fixture
def mock_domain_router_module(mock_domain_router):
    """Mock domain router module that returns prediction from mock_domain_router fixture"""
    from tests.conftest import create_prediction_from_signature
    from exo.models.signatures import DomainRouteSignature

    pred = create_prediction_from_signature(mock_domain_router, DomainRouteSignature)
    mock_module = MockDspyModule()
    mock_module._mock.return_value = pred  # Set the internal mock's return value
    return mock_module


@pytest.fixture
def mock_review_final_answer_module(mock_review):
    """Mock review final answer module that returns prediction from mock_review fixture"""
    from tests.conftest import create_prediction_from_signature
    from exo.models.signatures import FinalAnswerReviewStepSignature

    pred = create_prediction_from_signature(mock_review, FinalAnswerReviewStepSignature)
    mock_module = MockDspyModule()
    mock_module._mock.return_value = pred  # Set the internal mock's return value
    return mock_module


@pytest.fixture
def mock_action_module(mock_action):
    """Mock consolidated action module that returns prediction from mock_action fixture"""
    from tests.conftest import create_prediction_from_signature
    from exo.models.signatures import ActionSignature

    pred = create_prediction_from_signature(mock_action, ActionSignature)
    mock_module = MockDspyModule()
    mock_module._mock.return_value = pred  # Set the internal mock's return value
    return mock_module


# @pytest.fixture
# def mock_action_tool_call_module(mock_action_tool_call):
#     """Mock action tool call module that returns prediction from mock_action_tool_call fixture"""
#     from tests.conftest import create_prediction_from_signature
#     from exo.models.signatures import ActionToolCallSignature

#     pred = create_prediction_from_signature(mock_action_tool_call, ActionToolCallSignature)
#     mock_module = MockDspyModule()
#     mock_module._mock.return_value = pred  # Set the internal mock's return value
#     return mock_module


@pytest.fixture
def mock_browser_use_adapter():
    """Mock BrowserUseAdapter with no-op tools for testing"""
    mock_adapter = MagicMock(spec=BrowserUseAdapter)
    mock_adapter.extract_page_content = Mock(return_value='mocked return value for extract_page_content')
    mock_adapter.create_sync_tools.return_value = {
        'extract_page_content': mock_adapter.extract_page_content,
    }
    
    return mock_adapter


@pytest.fixture
def mock_agent(mock_routes_config, mock_reflection_module, mock_domain_router_module, mock_review_final_answer_module, mock_browser_use_adapter):
    """Create a ReActAgent with all modules mocked using pre-configured fixtures"""
    agent = ReActAgent(
        query="What is 2+2?",
        context="Simple math test",
        reflection_module=mock_reflection_module,
        routes_config=mock_routes_config,
        domain_router_module=mock_domain_router_module,
        # DISABLED: review_final_answer_module=mock_review_final_answer_module,
        browser_use_adapter=mock_browser_use_adapter,
        describe_image_module=MockDspyModule(),
        describe_audio_module=MockDspyModule(),
        describe_pdf_module=MockDspyModule(),
    )
    return agent


def create_binary_fetch_result_from_bytes(
    bytes_data: bytes,
    mime_type: str,
    url: str = "https://example.com/test",
    tmp_path: Optional[Path] = None,
) -> Any:
    """Helper for tests: write bytes to temp file and return BinaryFetchResult.
    
    Args:
        bytes_data: Binary data to write
        mime_type: MIME type for the data
        url: URL for the fetch result
        tmp_path: Optional pytest tmp_path fixture; creates temp dir if None
        
    Returns:
        BinaryFetchResult with file_path pointing to temp file
    """
    from exo.tools.web.browser_use_adapter import BinaryFetchResult
    import tempfile
    
    # Determine extension from mime type
    ext_map = {
        'image/jpeg': '.jpg',
        'image/png': '.png',
        'audio/mpeg': '.mp3',
        'audio/wav': '.wav',
        'application/pdf': '.pdf',
    }
    ext = ext_map.get(mime_type, '.bin')
    
    # Use provided tmp_path or create temp file
    if tmp_path:
        test_file = tmp_path / f"test{ext}"
        test_file.write_bytes(bytes_data)
        file_path = str(test_file)
    else:
        # Create temp file that won't be deleted (tests may need it to persist)
        fd, file_path = tempfile.mkstemp(suffix=ext)
        os.write(fd, bytes_data)
        os.close(fd)
    
    return BinaryFetchResult(
        file_path=file_path,
        url_final=url,
        status_code=200,
        headers={"content-type": mime_type},
        mime_type=mime_type,
        size_bytes=len(bytes_data),
    )

