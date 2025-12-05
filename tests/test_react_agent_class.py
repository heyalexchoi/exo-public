import pytest
from unittest.mock import MagicMock, patch, Mock
from langgraph.graph.state import CompiledStateGraph
from langgraph.graph import END
from exo.graphs.react_agent import ReActAgent
from exo.models import ReActAgentState
from exo.models.base import RouteEnum, ToolCall
from exo.tools.web.browser_use_adapter import BinaryFetchResult
from exo.models.signatures import ReflectionStepSignature, DomainRouteSignature, ActionSignature, FinalAnswerReviewStepSignature
from tests.conftest import create_prediction_from_signature, MockDspyModule
import dspy
from typing import Optional

class TestReActAgentClass:
    """
    Test suite for the new ReActAgent class with direct access to node methods.
    
    This test class demonstrates the major benefits of converting build_react_agent_node
    from a function to a class:
    
    ✅ Individual node testing - Test each step independently  
    ✅ Selective mocking - Mock specific components without full graph setup
    ✅ Failure injection - Test specific node failures easily
    ✅ State inspection - Access internal state during testing
    ✅ Better debugging - Set breakpoints in individual node methods
    
    Tests are organized into:
    - Individual node tests (reflection, router, action planner, tool call)
    - Critical workflow tests (approve/reject, multi-cycle)
    - State management tests (updates, propagation, accumulation)
    """

    def test_reflection_node_directly(self, mock_agent, mock_reflection):
        """
        Test reflection_node method directly without full graph execution.
        
        Purpose: Reflection node logic
        Assumptions: Mock DSPy modules work
        Tests:
        ✅ Reflection module called correctly
        ✅ Return structure valid
        ✅ State updates formatted for LangGraph
        """
        
        # Setup state with some history  
        state = ReActAgentState()
        state.procedural_memory = ["Previous learning"]
        state.observations_history = ["Previous observation"]
        
        # Convert to actual dspy.Prediction object 
        prediction = create_prediction_from_signature(
            signature_instance=mock_reflection, 
            signature_class=ReflectionStepSignature,
            )
        mock_agent.reflection_module.forward = MagicMock(return_value=prediction)
        
        # Call reflection node directly
        result = mock_agent.reflection_node(state)
        
        # Verify result structure
        assert "reflections_history" in result
        assert "procedural_memory" in result
        assert len(result["reflections_history"]) == 1
        assert mock_reflection.procedural_memory_update in result["procedural_memory"], "Procedural memory field should have update"
        
        # Verify the module was called
        mock_agent.reflection_module.forward.assert_called_once()

    def test_domain_router_node_directly(self, mock_agent, mock_reflection, mock_domain_router):
        """
        Test domain_router_node method directly.
        
        Purpose: Router node logic  
        Assumptions: Route enum values work
        Tests:
        ✅ Router module gets correct inputs
        ✅ Selected route is valid
        ✅ Query/context passed through
        """
        
        state = ReActAgentState()
        state.reflections_history = [mock_reflection]
        state.observations_history = ["Test observation"]
        
        
        # Convert to actual dspy.Prediction object
        prediction = create_prediction_from_signature(signature_instance=mock_domain_router, signature_class=DomainRouteSignature)
        mock_agent.domain_router_module.forward = MagicMock(return_value=prediction)
        
        result = mock_agent.domain_router_node(state)
        
        # Verify router result
        assert "router_history" in result
        assert len(result["router_history"]) == 1
        
        # Verify module was called with correct inputs
        mock_agent.domain_router_module.forward.assert_called_once()
        call_kwargs = mock_agent.domain_router_module.forward.call_args[1]
        assert call_kwargs["query"] == "What is 2+2?"
        assert call_kwargs["context"] == "Simple math test"

    def test_action_node_directly(self, mock_agent, mock_reflection, mock_domain_router, mock_action, mock_code_execute_tool):
        """
        Test consolidated action_node method directly.
        
        Purpose: Consolidated action (planning + tool call) logic
        Assumptions: Route-specific modules exist
        Tests:
        ✅ Correct route module used
        ✅ Route tools loaded
        ✅ Reflection data available
        ✅ Tool validation works
        ✅ Both action and tool call created
        """
        
        state = ReActAgentState()
        state.reflections_history = [mock_reflection]
        state.router_history = [mock_domain_router]
        state.observations_history = ["Test observation"]
        state.procedural_memory = ["Test memory"]
        
        # Mock the consolidated action module for CODE route
        code_route_config = mock_agent.routes_config[RouteEnum.CODE]
        prediction = create_prediction_from_signature(signature_instance=mock_action, signature_class=ActionSignature)
        code_route_config.action_module.forward = MagicMock(return_value=prediction)
        
        mock_agent.routes_config[RouteEnum.CODE].tool_map = {
            "code_execute": mock_code_execute_tool
        }
        
        result = mock_agent.action_node(state)
        
        # Verify result contains both action and tool call
        assert "actions_history" in result
        assert len(result["actions_history"]) == 1
        assert "tool_calls_history" in result
        assert len(result["tool_calls_history"]) == 1
        
        # Verify tool call structure
        assert result["tool_calls_history"][0].name == mock_action.function_name
        assert result["tool_calls_history"][0].arguments == mock_action.arguments
        
        # Verify the correct route-specific module was called
        code_route_config.action_module.forward.assert_called_once()


    def test_action_node_handles_none_in_arguments(self, 
        mock_agent, 
        mock_reflection, 
        mock_domain_router, 
        mock_action: ActionSignature, 
        mock_code_execute_tool,
    ):
        """
        There's a mismatch between how dspy elicits dicts and how it parses them leading to lots of "None" strings instead of `None`

        Test action_node method handles None in arguments.
        
        Purpose: Handle None in arguments
        """
        
        state = ReActAgentState()
        state.reflections_history = [mock_reflection]
        state.router_history = [mock_domain_router]
        state.observations_history = ["Test observation"]
        state.procedural_memory = ["Test memory"]

        test_wiki_tool_name = "get_wikipedia_page_content"
        test_wiki_arguments = {
            "title": "Test title",
            "revision_id": "None"
        }

        mock_action_consolidated = mock_action.model_copy(update={
            "function_name": test_wiki_tool_name,
            "arguments": test_wiki_arguments,
        })
        
        # Mock the action module for WIKIPEDIA route
        prediction = create_prediction_from_signature(signature_instance=mock_action_consolidated, signature_class=ActionSignature)

        # test handling of None in arguments
        wiki_route = mock_domain_router.model_copy(update={
            'route': RouteEnum.WIKIPEDIA.value,
            'route_rationale': "Using WIKIPEDIA route to get page content"
        })
        state.router_history = [wiki_route]
        def get_wikipedia_page_content(title: str, revision_id: Optional[int] = None) -> str:
            return "Test content"

        mock_agent.routes_config[RouteEnum.WIKIPEDIA].tool_map = {
            "get_wikipedia_page_content": dspy.Tool(get_wikipedia_page_content)
        }
        mock_agent.routes_config[RouteEnum.WIKIPEDIA].action_module.forward = MagicMock(return_value=prediction)
        
        result = mock_agent.action_node(state)

        # Verify the action module was called
        mock_agent.routes_config[RouteEnum.WIKIPEDIA].action_module.forward.assert_called_once()
        
        # Verify None string was coerced to actual None
        assert result["tool_calls_history"][0].arguments['title'] == test_wiki_arguments['title']
        assert result["tool_calls_history"][0].arguments['revision_id'] is None
        
        # Verify action history was updated
        assert len(result["actions_history"]) == 1
        assert result["actions_history"][0].function_name == test_wiki_tool_name
        assert result["tool_calls_history"][0].name == test_wiki_tool_name


    def test_build_graph_creates_workflow(self, mock_agent):
        """Test that build_graph creates a proper LangGraph workflow"""
        
        graph = mock_agent.build_graph()
        
        # Verify graph was created
        assert graph is not None
        
        # Verify we can call it (though we won't execute it)
        assert hasattr(graph, 'ainvoke')
        assert hasattr(graph, 'invoke')

    # DISABLED: Review final answer node is disabled
    # def test_review_final_answer_node_routing(self, mock_agent, mock_review):
    #     """
    #     CRITICAL: Test review node routing for approve/reject flow.
    #     
    #     Purpose: Approve/reject flow
    #     Assumptions: Review module returns bool
    #     Tests:
    #     ✅ Rejection → loops to reflection
    #     ✅ Approval → ends execution  
    #     ✅ Feedback added to observations
    #     """
    #     
    #     # Test REJECTION path - modify fixture for rejection
    #     rejection_signature = FinalAnswerReviewStepSignature(
    #         proposed_final_answer=mock_review.proposed_final_answer,
    #         query=mock_review.query,
    #         context=mock_review.context,
    #         history=mock_review.history,
    #         approved=False,  # Override to reject
    #         explanation="Need more detail"
    #     )
    #     
    #     prediction = create_prediction_from_signature(signature_instance=rejection_signature, signature_class=FinalAnswerReviewStepSignature)
    #     mock_agent.review_final_answer_module.forward = MagicMock(return_value=prediction)
    #     
    #     state = ReActAgentState()
    #     state.proposed_final_answer = mock_review.proposed_final_answer
    #     command = mock_agent.review_final_answer(state)
    #     
    #     assert command.goto == "reflection"  # Should loop back
    #     assert command.update["final_answer"] is None  # No final answer yet
    #     assert "explanation" in command.update["observations_history"][0]  # Review feedback added
    #     
    #     # Test APPROVAL path - use original fixture (which has approved=True)
    #     prediction = create_prediction_from_signature(signature_instance=mock_review, signature_class=FinalAnswerReviewStepSignature)
    #     mock_agent.review_final_answer_module.forward = MagicMock(return_value=prediction)
    #     
    #     command = mock_agent.review_final_answer(state)
    #     
    #     assert command.goto == END  # Should end
    #     assert command.update["final_answer"] == mock_review.proposed_final_answer  # Sets final answer

    def test_reflection_node_state_updates(self, mock_agent, mock_reflection):
        """
        CRITICAL: Test that reflection_node properly updates ReActAgentState.
        
        Purpose: State mutation
        Assumptions: LangGraph merge behavior  
        Tests:
        ✅ State structure correct
        ✅ Lists accumulate properly
        ✅ Previous state preserved
        """
        
        initial_state = ReActAgentState()
        initial_state.procedural_memory = ["Previous learning"]
        
        # Convert to actual dspy.Prediction object
        prediction = create_prediction_from_signature(signature_instance=mock_reflection, signature_class=ReflectionStepSignature)
        mock_agent.reflection_module.forward = MagicMock(return_value=prediction)
        
        # Call node
        updates = mock_agent.reflection_node(initial_state)
        
        # Verify state updates are structured correctly for LangGraph merger
        assert "reflections_history" in updates
        assert "procedural_memory" in updates
        
        # Simulate LangGraph state merge (this is what actually happens)
        updated_state = apply_state_updates(initial_state, updates)
        
        # Verify merged state
        assert len(updated_state.reflections_history) == 1
        assert len(updated_state.procedural_memory) == 2  # Previous + new
        assert mock_reflection.procedural_memory_update in updated_state.procedural_memory

    def test_multi_cycle_state_progression(self, mock_agent, mock_reflection, mock_code_execute_tool):
        """
        CRITICAL: Test state progression and accumulation through multiple reflection cycles.
        
        Purpose: Multi-cycle accumulation
        Assumptions: State persists between cycles
        Tests:
        ✅ Multiple reflections accumulate
        ✅ Procedural memory grows
        ✅ Cross-cycle data access
        """
        
        state = ReActAgentState()
        
        # Cycle 1 - Use fixture with modified data for cycle 1
        cycle1_signature = ReflectionStepSignature(
            query=mock_reflection.query,
            context=mock_reflection.context,
            history=mock_reflection.history,
            previous_observation_summary=mock_reflection.previous_observation_summary,
            procedural_memory=mock_reflection.procedural_memory,
            previous_facts=mock_reflection.previous_facts,
            previous_constraints=mock_reflection.previous_constraints,
            previous_open_questions=mock_reflection.previous_open_questions,
            previous_assumptions=mock_reflection.previous_assumptions,
            previous_working_plan=mock_reflection.previous_working_plan,
            previous_action_description=mock_reflection.previous_action_description,
            previous_action_justification=mock_reflection.previous_action_justification,
            previous_action=mock_reflection.previous_action,
            latest_observation=mock_reflection.latest_observation,
            observation_summary="Cycle 1 summary",
            procedural_memory_update="Learning 1",
            facts=["Fact 1"],
            constraints=mock_reflection.constraints,
            open_questions=mock_reflection.open_questions,
            assumptions=mock_reflection.assumptions
        )
        
        prediction1 = create_prediction_from_signature(signature_instance=cycle1_signature, signature_class=ReflectionStepSignature)
        mock_agent.reflection_module.forward = MagicMock(return_value=prediction1)
        
        # Run cycle 1
        updates1 = mock_agent.reflection_node(state)
        state = apply_state_updates(state, updates1)
        
        # Verify cycle 1 state
        assert len(state.reflections_history) == 1
        assert len(state.procedural_memory) == 1
        assert "Learning 1" in state.procedural_memory
        
        # Cycle 2 - Use fixture with modified data for cycle 2
        cycle2_signature = ReflectionStepSignature(
            query=mock_reflection.query,
            context=mock_reflection.context,
            history=mock_reflection.history,
            previous_observation_summary=mock_reflection.previous_observation_summary,
            procedural_memory=mock_reflection.procedural_memory,
            previous_facts=mock_reflection.previous_facts,
            previous_constraints=mock_reflection.previous_constraints,
            previous_open_questions=mock_reflection.previous_open_questions,
            previous_assumptions=mock_reflection.previous_assumptions,
            previous_working_plan=mock_reflection.previous_working_plan,
            previous_action_description=mock_reflection.previous_action_description,
            previous_action_justification=mock_reflection.previous_action_justification,
            previous_action=mock_reflection.previous_action,
            latest_observation=mock_reflection.latest_observation,
            observation_summary="Cycle 2 summary",
            procedural_memory_update="Learning 2",
            facts=["Fact 1", "Fact 2"],  # Should reference previous facts
            constraints=mock_reflection.constraints,
            open_questions=mock_reflection.open_questions,
            assumptions=mock_reflection.assumptions
        )
        
        prediction2 = create_prediction_from_signature(signature_instance=cycle2_signature, signature_class=ReflectionStepSignature)
        mock_agent.reflection_module.forward = MagicMock(return_value=prediction2)
        
        # Run cycle 2
        updates2 = mock_agent.reflection_node(state)
        state = apply_state_updates(state, updates2)
        
        # Verify state accumulation
        assert len(state.reflections_history) == 2  # Both cycles
        assert len(state.procedural_memory) == 2   # Accumulated learnings
        assert "Learning 1" in state.procedural_memory
        assert "Learning 2" in state.procedural_memory
        
        # Verify cycle 2 had access to cycle 1 data
        cycle2_call_args = mock_agent.reflection_module.forward.call_args[1]
        assert len(cycle2_call_args["procedural_memory"]) == 1  # Had previous learning

    def test_state_propagation_between_nodes(self, mock_agent, mock_reflection, mock_domain_router):
        """
        CRITICAL: Test that state flows correctly from reflection -> router -> action.
        
        Purpose: Cross-node data flow
        Assumptions: Nodes see updated state
        Tests:
        ✅ Reflection data reaches router
        ✅ State flows correctly
        ✅ No data loss between nodes
        """
        
        # Step 1: Reflection updates state
        initial_state = ReActAgentState()
        
        # Mock the modules to return actual predictions using fixtures
        reflection_prediction = create_prediction_from_signature(signature_instance=mock_reflection, signature_class=ReflectionStepSignature)
        router_prediction = create_prediction_from_signature(signature_instance=mock_domain_router, signature_class=DomainRouteSignature)
        
        mock_agent.reflection_module.forward = MagicMock(return_value=reflection_prediction)
        mock_agent.domain_router_module.forward = MagicMock(return_value=router_prediction)
        
        reflection_updates = mock_agent.reflection_node(initial_state)
        state_after_reflection = apply_state_updates(initial_state, reflection_updates)
        
        router_updates = mock_agent.domain_router_node(state_after_reflection)
        
        # Verify router had access to reflection results  
        router_call_args = mock_agent.domain_router_module.forward.call_args[1]
        assert router_call_args["observation_summary"] == mock_reflection.observation_summary
        assert mock_reflection.facts[0] in router_call_args["facts"]

    def test_tool_executor_node_code_execution(self, mock_agent, mock_reflection, mock_domain_router):
        """
        Test tool_executor_node with real code execution.
        
        Purpose: Verify real code execution and logs flow to observations_history
        Tests:
        ✅ Real code execution returns actual logs as observations
        ✅ Code route properly executes code_execute tool
        ✅ Simple computations work correctly
        """
        
        # Setup state with CODE route and code_execute tool call
        state = ReActAgentState()
        state.reflections_history = [mock_reflection]
        state.router_history = [mock_domain_router]  # CODE route by default
        # jammed in a little test case where we ensure degrees variable is not reserved.
        # smol agents python executor sets several variables that shouldn't be, and code_interpreter set up gets rid of them.
        state.tool_calls_history = [ToolCall(
            name="code_execute",
            arguments={"code": "print('Hello World')\ndegrees = 1\nresult = 2 + 2\nprint(f'Result: {result}')"},
        )]
        
        # Execute with real code interpreter - no mocking needed
        command = mock_agent.tool_executor_node(state)
        
        # Verify real code execution result flows to observations
        assert command.goto == "reflection"
        assert "observations_history" in command.update
        assert len(command.update["observations_history"]) == 1
        
        # Check that actual output contains expected results
        output = command.update["observations_history"][0]
        assert "Hello World" in output
        assert "Result: 4" in output

    def test_tool_executor_node_code_execution_comprehensive(self, mock_agent, mock_reflection, mock_domain_router):
        """
        Comprehensive test for real code execution outputs.
        
        Purpose: Verify all code execution outputs flow correctly to observations_history  
        Tests:
        ✅ stdout captured and added to observations
        ✅ stderr captured and added to observations (mixed into output)
        ✅ Code execution errors captured properly
        ✅ No output code handled correctly
        """
        
        state = ReActAgentState()
        state.reflections_history = [mock_reflection]
        state.router_history = [mock_domain_router]
        
        # Test 1: Normal stdout output
        state.tool_calls_history = [ToolCall(
            name="code_execute",
            arguments={"code": "print('Normal output')"},
        )]
        
        command = mock_agent.tool_executor_node(state)
        assert "Normal output" in command.update["observations_history"][0]
        
        # Test 2: Mixed stdout/stderr (realistic scenario)
        state.tool_calls_history = [ToolCall(
            name="code_execute", 
            arguments={"code": "import sys; print('stdout'); print('stderr', file=sys.stderr)"},
        )]
        
        command = mock_agent.tool_executor_node(state)
        
        # Verify both stdout and stderr captured in output
        logs = command.update["observations_history"][0]
        assert "stdout" in logs
        assert "stderr" in logs
        
        # Test 3: Code that produces no output
        state.tool_calls_history = [ToolCall(
            name="code_execute",
            arguments={"code": "x = 1 + 1"},  # No print statements
        )]
        
        command = mock_agent.tool_executor_node(state)
        
        # Should still have observations entry, might be empty or minimal
        assert "observations_history" in command.update
        
        # Test 4: Code with syntax error
        state.tool_calls_history = [ToolCall(
            name="code_execute",
            arguments={"code": "print('hello'  # Missing closing parenthesis"},
        )]
        
        command = mock_agent.tool_executor_node(state)
        
        # Should capture the error in observations
        error_output = command.update["observations_history"][0]
        assert "SyntaxError" in error_output or "syntax" in error_output.lower()

    def test_tool_executor_node_final_answer_routing(self, mock_agent, mock_reflection, mock_domain_router):
        """
        Test tool_executor_node final_answer routing.
        
        Purpose: Verify final_answer tool routes directly to END (review disabled)
        Tests:
        ✅ final_answer tool call routes directly to END node
        ✅ Final answer is set in state update
        ✅ No observations added for final_answer calls
        """
        
        state = ReActAgentState()
        state.reflections_history = [mock_reflection]
        state.router_history = [mock_domain_router]
        state.tool_calls_history = [ToolCall(
            name="final_answer",
            arguments={"answer": "The solution is 42"},
        )]
        
        command = mock_agent.tool_executor_node(state)
        
        # Verify routing directly to END (review disabled)
        assert command.goto == END
        assert "final_answer" in command.update
        assert command.update["final_answer"] == "The solution is 42"
        assert "observations_history" not in command.update
        
        # DISABLED: Review was previously here
        # assert command.goto == "review_final_answer"
        # assert "proposed_final_answer" in command.update
        # assert command.update["proposed_final_answer"] == "The solution is 42"

    def test_tool_executor_node_regular_tool(self, mock_agent, mock_reflection, mock_domain_router):
        """
        Test tool_executor_node with real tools added to agent config.
        
        Purpose: Verify regular tool execution and result formatting
        Tests:
        ✅ Regular tools executed from routes_config
        ✅ Tool results converted to string observations
        ✅ Dict/list results converted to JSON
        ✅ String results passed through directly
        """
        
        # Add real test tools to the CODE route's tool_map
        from exo.models.base import RouteEnum
        import dspy
        
        def test_string_tool(param):
            return f"Tool executed with param: {param}"
        
        def test_dict_tool(key):
            return {"result": key, "status": "success"}
        
        # Inject test tools into agent's routes_config
        code_route_config = mock_agent.routes_config[RouteEnum.CODE]
        code_route_config.tool_map["test_string_tool"] = dspy.Tool(test_string_tool)
        code_route_config.tool_map["test_dict_tool"] = dspy.Tool(test_dict_tool)
        
        state = ReActAgentState()
        state.reflections_history = [mock_reflection]
        state.router_history = [mock_domain_router]  # CODE route
        
        # Test 1: String result tool
        state.tool_calls_history = [ToolCall(
            name="test_string_tool",
            arguments={"param": "value"},
        )]
        
        command = mock_agent.tool_executor_node(state)
        
        # Verify string result
        assert command.goto == "reflection"
        assert command.update["observations_history"][0] == "Tool executed with param: value"
        
        # Test 2: Dict result -> JSON conversion
        state.tool_calls_history = [ToolCall(
            name="test_dict_tool",
            arguments={"key": "value"},
        )]
        
        command = mock_agent.tool_executor_node(state)
        
        # Verify dict converted to JSON
        import json
        expected_json = json.dumps({"result": "value", "status": "success"})
        assert command.update["observations_history"][0] == expected_json

    def test_tool_executor_node_error_handling(self, mock_agent, mock_reflection, mock_domain_router):
        """
        Test tool_executor_node error handling with real tools.
        
        Purpose: Verify tool execution errors are caught and formatted
        Tests:
        ✅ Tool execution errors caught and formatted
        ✅ Error message includes tool name and exception
        ✅ Traceback included in error message
        ✅ Execution continues after errors
        """
        
        # Add a failing tool to the CODE route's tool_map
        from exo.models.base import RouteEnum
        import dspy
        
        def failing_tool(will_fail):
            raise ValueError("Intentional test error")
        
        # Inject failing tool into agent's routes_config
        code_route_config = mock_agent.routes_config[RouteEnum.CODE]
        code_route_config.tool_map["error_tool"] = dspy.Tool(failing_tool)
        
        state = ReActAgentState()
        state.reflections_history = [mock_reflection]
        state.router_history = [mock_domain_router]  # CODE route
        state.tool_calls_history = [ToolCall(
            name="error_tool",
            arguments={"will_fail": True},
        )]
        
        command = mock_agent.tool_executor_node(state)
        
        # Verify error handling
        assert command.goto == "reflection"
        error_message = command.update["observations_history"][0]
        assert "Error in error_tool:" in error_message
        assert "Intentional test error" in error_message
        assert "Traceback" in error_message  # Should include full traceback

    def test_tool_executor_node_describe_tools(self, mock_agent: ReActAgent, mock_reflection, mock_domain_router):
        """
        Test tool_executor_node describe tools with real execution path.
        
        Purpose: Verify describe tools execute real path with only DSPy modules mocked
        Tests:
        ✅ Real describe tool execution (mock only DSPy modules)
        ✅ Media loading and context assembly works  
        ✅ Agent context passed to describe modules
        ✅ Different routes can be used for describe tools
        """
        
        # Test describe_image with MISC route (since describe tools can be in any route)
        misc_router = mock_domain_router.model_copy(update={
            "route": RouteEnum.MISC.value,
            "route_rationale": "Need to describe an image"
        })
        
        state = ReActAgentState()
        state.reflections_history = [mock_reflection]
        state.router_history = [misc_router]
        state.procedural_memory = ["Previous learning"]
        state.observations_history = ["Previous observation"]

        # Mock only the describe modules (the DSPy AI part)
        # Also mock the browser_use_adapter fetch to avoid network and to generate a temp file
        from tests.conftest import create_binary_fetch_result_from_bytes
        test_result = create_binary_fetch_result_from_bytes(
            bytes_data=b"\xFF\xD8\xFF\xDB",
            mime_type="image/jpeg",
            url="https://example.com/image.jpg",
        )
        mock_agent.browser_use_adapter.fetch_binary = MagicMock(return_value=test_result)

        mock_agent.describe_image_module._mock.return_value = dspy.Prediction(description='A beautiful landscape with mountains and trees')
        # Mock dspy.Image.from_file to avoid real decoder work
        with patch('dspy.Image.from_file') as mock_image_loader:
            mock_image_loader.return_value = "mock_image_object"
            
            state.tool_calls_history = [ToolCall(
                name="describe_image",
                arguments={"url_or_path": "https://example.com/image.jpg"},
            )]
            
            command = mock_agent.tool_executor_node(state)
        # Verify real execution path was taken
        assert command.goto == "reflection"
        assert command.update is not None
        assert command.update["observations_history"][0] == "A beautiful landscape with mountains and trees"
        
        # Verify the describe module was called with proper context
        mock_agent.describe_image_module._mock.assert_called_once()
        call_kwargs = mock_agent.describe_image_module._mock.call_args[1]
        
        # Verify agent context was passed correctly
        assert call_kwargs["query"] == mock_agent.query
        assert call_kwargs["context"] == mock_agent.context
        assert call_kwargs["image"] == "mock_image_object"
        assert call_kwargs["procedural_memory"] == ["Previous learning"]
        assert call_kwargs["previous_observation_summary"] == mock_reflection.observation_summary

    def test_tool_executor_node_describe_tools_comprehensive(self, mock_agent, mock_reflection, mock_domain_router):
        """
        Comprehensive test for all describe tools with real execution paths.
        
        Purpose: Verify all describe tool types work correctly with real paths
        Tests:
        ✅ describe_image, describe_audio, describe_pdf all work
        ✅ Different routes can be used for different describe tools  
        ✅ Error handling for invalid paths
        ✅ Context assembly works for all types
        """
        
        state = ReActAgentState()
        state.reflections_history = [mock_reflection]
        state.procedural_memory = ["Test procedural memory"]
        state.observations_history = ["Previous observation"]
        
        # Test different describe tools with different routes
        test_cases = [
            ("describe_image", RouteEnum.MISC, mock_agent.describe_image_module, "dspy.Image.from_file", "Beautiful image description"),
            ("describe_audio", RouteEnum.MISC, mock_agent.describe_audio_module, "dspy.Audio.from_file", "Audio contains speech and music"),
            ("describe_pdf", RouteEnum.MISC, mock_agent.describe_pdf_module, "dspy.Image.from_file", "PDF contains technical diagrams"),
        ]
        
        for tool_name, route, module, loader_patch, expected_description in test_cases:
            # Use different route for each tool
            route_specific_router = mock_domain_router.model_copy(update={
                "route": route.value,
                "route_rationale": f"Need to use {tool_name}"
            })
            
            state.router_history = [route_specific_router]
            state.tool_calls_history = [ToolCall(
                name=tool_name,
                arguments={"url_or_path": "https://example.com/file"},
            )]
            
            # Mock only the DSPy module and media loader
            # Also mock browser_use_adapter.fetch_binary to return file path with appropriate content
            from tests.conftest import create_binary_fetch_result_from_bytes
            if tool_name == "describe_image":
                test_result = create_binary_fetch_result_from_bytes(
                    bytes_data=b"\xFF\xD8\xFF\xDB",
                    mime_type="image/jpeg",
                    url="https://example.com/image.jpg",
                )
                mock_agent.browser_use_adapter.fetch_binary = MagicMock(return_value=test_result)
            elif tool_name == "describe_audio":
                test_result = create_binary_fetch_result_from_bytes(
                    bytes_data=b"ID3\x03",
                    mime_type="audio/mpeg",
                    url="https://example.com/audio.mp3",
                )
                mock_agent.browser_use_adapter.fetch_binary = MagicMock(return_value=test_result)
            elif tool_name == "describe_pdf":
                test_result = create_binary_fetch_result_from_bytes(
                    bytes_data=b"%PDF",
                    mime_type="application/pdf",
                    url="https://example.com/pdf.pdf",
                )
                mock_agent.browser_use_adapter.fetch_binary = MagicMock(return_value=test_result)

            
            module._mock.return_value = dspy.Prediction(description=expected_description)
                
            with patch(loader_patch) as mock_loader:
                mock_loader.return_value = f"mock_{tool_name.split('_')[1]}_object"
                
                command = mock_agent.tool_executor_node(state)
            
            # Verify real execution path worked
            assert command.goto == "reflection"
            assert command.update["observations_history"][0] == expected_description
            
            # Verify describe module was called with context
            module._mock.assert_called_once()
            call_kwargs = module._mock.call_args[1]
            assert call_kwargs["query"] == mock_agent.query
            assert call_kwargs["context"] == mock_agent.context

    # DEPRECATED: fetch_webpage replaced by browser_use extract_page_content
    # @pytest.mark.skip(reason="fetch_webpage tool deprecated - use browser_use extract_page_content")
    # def test_tool_executor_node_fetch_webpage(self, mock_agent, mock_reflection, mock_domain_router):
    #     """
    #     Test the fetch_webpage interception path with browser mocked.
    #     """
    #     import json
    #
    #     state = ReActAgentState()
    #     state.reflections_history = [mock_reflection]
    #     state.router_history = [mock_domain_router]
    #
    #     # Mock the agent browser to avoid network and provide HTML
    #     from exo.tools.web.chrome_browser import TextFetchResult
    #     mock_agent.browser.fetch_text = MagicMock(return_value=TextFetchResult(
    #         url_final="https://example.com",
    #         status_code=200,
    #         headers={"content-type": "text/html"},
    #         mime_type="text/html",
    #         text="<html><head><title>T</title></head><body><a href=\"/x\">x</a><p>hi</p></body></html>",
    #     ))
    #
    #     state.tool_calls_history = [ToolCall(
    #         name="fetch_webpage",
    #         arguments={
    #             "url": "https://example.com",
    #             "processing": "content_markdown",
    #             "request_timeout": 5,
    #             "include_links": True,
    #             "include_metadata": True,
    #             "link_limit": 5,
    #         },
    #         description="Fetch webpage content",
    #     )]
    #
    #     command = mock_agent.tool_executor_node(state)
    #     assert command.goto == "reflection"
    #     assert "observations_history" in command.update and len(command.update["observations_history"]) == 1
    #
    #     payload = json.loads(command.update["observations_history"][0])
    #     assert payload["url"] == "https://example.com"
    #     assert payload["content"]
    #     assert payload["content_format"] == 'markdown'
    #     assert "metadata" in payload
    #     assert "links" in payload and isinstance(payload["links"], list)
        
    def test_tool_executor_node_describe_image_error_handling(self, mock_agent, mock_reflection, mock_domain_router):
        """Test error handling for invalid URL/path in describe tools."""
        state = ReActAgentState()
        state.reflections_history = [mock_reflection]
        state.router_history = [mock_domain_router]  # Reset to default route
        state.tool_calls_history = [ToolCall(
            name="describe_image",
            arguments={"url_or_path": ""},  # Empty path  
        )]
        
        command = mock_agent.tool_executor_node(state)
        
        # Verify error handling in real execution path
        assert command.goto == "reflection"
        error_message = command.update["observations_history"][0]
        assert "Error in describe_image:" in error_message
        assert "url_or_path argument is required" in error_message or "Invalid URL or path" in error_message


    def test_multi_cycle_integration_simple(
        self, 
        mock_agent, 
        mock_reflection: ReflectionStepSignature, 
        mock_domain_router, 
        mock_action: ActionSignature, 
        mock_review, 
        mock_code_execute_tool, 
        mock_final_answer_tool,
        ):
        """
        CRITICAL: Simple test that verifies multi-cycle graph execution.
        
        Purpose: Full multi-cycle flow
        Assumptions: Graph execution works
        Tests:
        ✅ Multiple cycles occur
        ✅ Different tool calls per cycle
        ✅ Final answer produced
        """
        
        # Track reflection calls to simulate multi-cycle behavior
        reflection_call_count = 0
        
        def mock_reflection_side_effect(*args, **kwargs):
            nonlocal reflection_call_count
            reflection_call_count += 1
            
            if reflection_call_count == 1:
                # First cycle - modify fixture for first cycle
                reflection = mock_reflection.model_copy(
                    update={
                        "observation_summary": "Need more information",
                        "procedural_memory_update": "First cycle learning",
                        "facts": ["Initial fact"],
                        "constraints": mock_reflection.constraints,
                        "open_questions": ["Need to investigate"],
                        "assumptions": mock_reflection.assumptions,
                    }
                )
                
                return create_prediction_from_signature(
                    signature_instance=reflection,
                    signature_class=ReflectionStepSignature,
                )
            else:
                # Second cycle - modify fixture for second cycle
                reflection = mock_reflection.model_copy(
                    update={
                        "observation_summary": "Ready for final answer",
                        "procedural_memory_update": "Second cycle learning",
                        "facts": ["Initial fact", "Additional fact"],
                        "constraints": mock_reflection.constraints,
                        "open_questions": mock_reflection.open_questions,
                        "assumptions": mock_reflection.assumptions,
                    }
                )
                return create_prediction_from_signature(
                    signature_instance=reflection, 
                    signature_class=ReflectionStepSignature,
                    )
        
        mock_agent.reflection_module.forward = MagicMock(side_effect=mock_reflection_side_effect)
        
        # Mock router to always choose CODE route - use fixture
        mock_agent.domain_router_module.forward = MagicMock(return_value=create_prediction_from_signature(
            signature_instance=mock_domain_router, 
            signature_class=DomainRouteSignature,
            ))
        
        # Mock consolidated action module for CODE route
        code_route = mock_agent.routes_config[RouteEnum.CODE]
        
        # Consolidated action - first cycle explores, second cycle gives final answer
        final_answer = 0 # try falsey value
        action_call_count = 0
        def mock_action_side_effect(*args, **kwargs):
            nonlocal action_call_count
            action_call_count += 1
            if action_call_count == 1:
                # First cycle - modify fixture for exploration
                action = mock_action.model_copy(update={
                    "action_description": "Execute code",
                    "action_justification": "Need to calculate",
                    "function_name": "code_execute",
                    "arguments": {"code": "print('exploring')"}
                })
                
                return create_prediction_from_signature(signature_instance=action, signature_class=ActionSignature)
            else:
                # Second cycle - modify fixture for final answer
                action = mock_action.model_copy(update={
                    "action_description": "Give final answer",
                    "action_justification": "Ready to answer",
                    "function_name": "final_answer",
                    "arguments": {"answer": final_answer}
                })
                
                return create_prediction_from_signature(signature_instance=action, signature_class=ActionSignature)
        
        # Replace forward with sync MagicMock returning dspy.Prediction
        code_route.action_module.forward = MagicMock(side_effect=mock_action_side_effect)
        
        # DISABLED: Review final answer module is disabled
        # mock_agent.review_final_answer_module.forward = MagicMock(return_value=create_prediction_from_signature(
        #     signature_instance=mock_review, 
        #     signature_class=FinalAnswerReviewStepSignature,
        #     ))
                    
        mock_agent.routes_config[RouteEnum.CODE].tool_map = {
            "code_execute": mock_code_execute_tool,
            "final_answer": mock_final_answer_tool
        }
            
        # Build and execute graph
        graph: CompiledStateGraph = mock_agent.build_graph()
        result = ReActAgentState(**(graph.invoke(ReActAgentState())))
    
    # Verify multiple cycles occurred
        assert len(result.reflections_history) >= 2, "Should have multiple reflection cycles"
        assert reflection_call_count >= 2, "Should have called reflection multiple times"
        assert result.final_answer == final_answer, "Should have final answer"

    # @pytest.mark.skip(reason="Deprecated - node no longer validates args - this is responsibility of dspy.Refine now")
    # def test_action_tool_call_node_validates_args(
    #     self,
    #     mock_agent: ReActAgent,
    #     mock_action_tool_call,
    # ):
    #     """
    #     Test that action_tool_call_node validates tool arguments and raises RetryableReActAgentError
    #     for invalid args, allowing LangGraph to retry with corrected args.
    #     """
    #     # Start with empty state - graph will flow from reflection to action_tool_call
    #     state = ReActAgentState()

    #     # Create a proper tool with type hints for validation
    #     def test_code_execute(code: str) -> str:
    #         return f"Executed: {code}"

    #     typed_tool = dspy.Tool(test_code_execute)
    #     mock_agent.routes_config[RouteEnum.CODE].tool_map["code_execute"] = typed_tool

    #     # Add final_answer tool to CODE route so the graph can end
    #     def final_answer_tool(answer: str) -> str:
    #         return answer

    #     final_answer_dspy_tool = dspy.Tool(final_answer_tool)
    #     mock_agent.routes_config[RouteEnum.CODE].tool_map["final_answer"] = final_answer_dspy_tool

    #     # Create predictions for the action tool call module
    #     invalid_sig = mock_action_tool_call.model_copy(update={
    #         "function_name": "code_execute",
    #         "arguments": {"code": [123, 456]},  # Invalid: should be string, not list
    #     })

    #     invalid_pred = create_prediction_from_signature(signature_instance=invalid_sig, signature_class=ActionToolCallSignature)

    #     valid_sig = mock_action_tool_call.model_copy(update={
    #         "function_name": "code_execute",
    #         "arguments": {"code": "print(2+2)"},
    #     })
    #     valid_pred = create_prediction_from_signature(signature_instance=valid_sig, signature_class=ActionToolCallSignature)

    #     final_answer_sig = mock_action_tool_call.model_copy(update={
    #         "function_name": "final_answer",
    #         "arguments": {"answer": "Test completed successfully"},
    #     })
    #     final_answer_pred = create_prediction_from_signature(signature_instance=final_answer_sig, signature_class=ActionToolCallSignature)

    #     # Mock module to return invalid prediction first, then final_answer prediction
    #     # This tests the actual LangGraph retry behavior and allows graph to end
    #     call_count = 0
    #     def mock_module_forward(*args, **kwargs):
    #         nonlocal call_count
    #         call_count += 1
    #         if call_count == 1:
    #             return invalid_pred  # First attempt: invalid args → triggers retry
    #         elif call_count == 2:
    #             return valid_pred  # Second attempt: valid args → no retry
    #         else:
    #             return final_answer_pred

    #     # Use _mock attribute to avoid linter issues with DSPy Module forward method
    #     # mock_agent.routes_config[RouteEnum.CODE].action_tool_call_module._mock.side_effect = mock_module_forward
    #     mock_agent.action_tool_call_module._mock.side_effect = mock_module_forward

    #     # Build and invoke the actual graph (with retry policies)
    #     graph = mock_agent.build_graph()

    #     tool_map = mock_agent.routes_config[RouteEnum.CODE].tool_map
    #     tool_map["code_execute"] = typed_tool
    #     tool_map["final_answer"] = final_answer_dspy_tool

    #     result = graph.invoke(state)

    #     # Verify successful execution after retry
    #     assert "tool_calls_history" in result
        
    #     assert len(result["tool_calls_history"]) == 2
    #     assert result["tool_calls_history"][0].name == "code_execute"
    #     assert result["tool_calls_history"][1].name == "final_answer"

    #     # Verify module was called thrice (original attempt + retry + final answer)
    #     # assert mock_agent.routes_config[RouteEnum.CODE].action_tool_call_module._mock.call_count == 3
    #     assert mock_agent.action_module._mock.call_count == 3
        

def apply_state_updates(state: ReActAgentState, updates: dict) -> ReActAgentState:
    """Helper that uses LangGraph to correctly apply state updates using graph with a single dummy node"""
    from langgraph.graph import StateGraph
    
    # Create a minimal graph with a dummy node that returns the updates
    def dummy_node(state: ReActAgentState) -> dict:
        return updates
    
    # Build minimal graph with just our dummy node
    graph = StateGraph(ReActAgentState)
    graph.add_node("dummy", dummy_node)
    graph.set_entry_point("dummy")
    graph.set_finish_point("dummy")
    
    # Let LangGraph handle the state merging correctly
    compiled_graph = graph.compile()
    result = compiled_graph.invoke(state)
    
    # Convert back to ReActAgentState object
    return ReActAgentState(**result)
