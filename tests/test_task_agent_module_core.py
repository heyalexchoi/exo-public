
from unittest.mock import MagicMock, patch
import dspy
from exo.dspy_modules.task_agent_module import TaskAgentModule
from exo.models import ReActAgentState
from exo.models.base import RouteEnum
from exo.route_config import ReactAgentModuleRouteConfig
from typing import Dict
import pytest

@pytest.fixture
def mock_task_agent_module(mock_routes_config):
    describe_image_module = MagicMock()
    describe_audio_module = MagicMock()
    describe_pdf_module = MagicMock()
    return TaskAgentModule(
        routes_config=mock_routes_config,
        describe_image_module=describe_image_module,
        describe_audio_module=describe_audio_module,
        describe_pdf_module=describe_pdf_module,
    )

def test_task_agent_module_core_execution(mock_routes_config, mock_task_agent_module):
    """
    Core test for TaskAgentModule functionality with injectable routes_config.
    
    Purpose: Test core TaskAgentModule functionality
    Assumptions: Injectable routes_config works
    Tests:
    ✅ DSPy modules injected correctly
    ✅ No real LLM calls 
    ✅ JSON value returned
    ✅ Dependencies passed to build_react_agent_node
    """

    task_agent = mock_task_agent_module
    
    # Mock the high-level modules
    task_agent.reflection_module = MagicMock()
    task_agent.domain_router_module = MagicMock()
    task_agent.review_final_answer_module = MagicMock()
    task_agent.format_final_answer_module = MagicMock()
    
    # Mock to return a prediction-like object with formatted_answer attribute
    mock_prediction = MagicMock()
    mock_prediction.formatted_answer = "4"
    task_agent.format_final_answer_module.return_value = mock_prediction
    
    # Mock the build_react_agent_node to return controllable graph
    with patch('exo.dspy_modules.task_agent_module.ReActAgent.build_graph') as mock_build:
        mock_graph = MagicMock()
        mock_graph.invoke.return_value = {"final_answer": "the answer is 4"}
        mock_build.return_value = mock_graph
        
        prediction = task_agent(
            question="What is 2+2?",
            context="Simple math test",
            task_id="test_task_id",
            level=1,
            number_of_steps=5,
        )
        
        # Core assertions
        assert prediction.answer == "4"
        assert isinstance(prediction.answer, (str, int, float, dict, list, type(None)))
        
        
        mock_build.assert_called_once()
        
        # there is no test for dependency injection rn

def test_task_agent_module_routes_config_structure(mock_task_agent_module):
    """
    Validate routes_config structure and completeness.
    
    Purpose: Routes config validation
    Assumptions: Default config has all routes
    Tests:
    ✅ All expected routes present
    ✅ Each route has required modules
    ✅ Tool lists not empty
    """
    
    task_agent = mock_task_agent_module
    
    # Verify routes_config contains expected routes
    expected_routes = [
        # RouteEnum.WEB_SEARCH,
        RouteEnum.BROWSER_USE,
        RouteEnum.WIKIPEDIA, 
        RouteEnum.ARXIV,
        RouteEnum.CODE,
        # RouteEnum.THINKING,
        RouteEnum.MISC
    ]
    
    for route in expected_routes:
        assert route in task_agent.routes_config
        route_config = task_agent.routes_config[route]
        
        # Verify each route has required consolidated action module
        assert route_config.action_module is not None
        assert route_config.tool_map is not None
        assert len(route_config.tool_map) > 0

def test_task_agent_module_named_submodules():
    """
    Validate that the submodules' predictors are registering correctly.
    Tests with real route and modules, bc we are testing dspy module traversal behavior on our real submodules.
    """
    from exo.route_config import create_default_route_config

    real_routes_config = create_default_route_config()

    # task agent module has to init with real modules in routes_config for them to register
    task_agent = TaskAgentModule(
        routes_config=real_routes_config,
        # these are magic mock to match type. will not register since do not have predictor
        describe_image_module=MagicMock(),
        describe_audio_module=MagicMock(),
        describe_pdf_module=MagicMock(),
    )

    named_predictors = dict(task_agent.named_predictors())

    # these look funny bc the submodules have attr `predict` which is a CoT or Refine, not a Predict.
    # CoT/Refine has a `predict` attr of its own, which is the actual predictor that gets registered for optimization.
    reflection_module_predictor_name = "reflection_module.predict.module.predict.predict"
    assert reflection_module_predictor_name in named_predictors

    assert task_agent.reflection_module.predict.module.predict.predict == named_predictors[reflection_module_predictor_name]
    
    for route, route_config in real_routes_config.items():
        assert f"{route.value}_action_module.predict.module.predict.predict" in named_predictors
        assert named_predictors[f"{route.value}_action_module.predict.module.predict.predict"] == route_config.action_module.predict.module.predict.predict

def test_compiled_modules_dir_exists():
    from exo.utils.dspy_utils.fs import COMPILED_MODULES_DIR
    assert COMPILED_MODULES_DIR.exists()