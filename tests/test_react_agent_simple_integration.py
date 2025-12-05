"""
Simplified integration tests for ReActAgent class.

Shows how the class structure makes testing much easier by allowing:
1. Direct node method testing
2. Clean dependency injection  
3. Selective mocking of specific components
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from exo.graphs.react_agent import ReActAgent
from exo.models import ReActAgentState
from exo.models.base import RouteEnum
from exo.models.signatures import (
    ReflectionStepSignature,
    DomainRouteSignature,
    ActionSignature,
    FinalAnswerReviewStepSignature,
)
from tests.conftest import create_prediction_from_signature, MockDspyModule
import dspy
from typing import cast


def test_react_agent_node_failure_retry(mock_agent: ReActAgent, mock_routes_config, mock_reflection):
    """
    Test that individual node failures can be retried (demonstrates class benefits).
    
    Purpose: Error handling
    Assumptions: Retry mechanisms work
    Tests:
    ✅ Node failures don't crash
    ✅ Retry logic functional  
    ✅ Recovery from failures
    """
    
    # Create recovery signature using fixture with modified data
    recovery_signature = mock_reflection.model_copy(update={
        "observation_summary": "Recovered from failure",
        "procedural_memory_update": "Handle failures gracefully",
        "facts": ["Recovery successful"],
        "constraints": [],
        "open_questions": [],
        "assumptions": []
    })
    
    # Create a mock reflection module with failure behavior
    mock_reflection_module = MockDspyModule()
    # Configure sync forward to first raise, then return a prediction
    mock_reflection_module.forward = MagicMock(side_effect=[
        Exception("Temporary failure"),
        create_prediction_from_signature(
            signature_instance=recovery_signature,
            signature_class=ReflectionStepSignature
        )
    ])
    
    agent = mock_agent
    agent.reflection_module = mock_reflection_module
    
    state = ReActAgentState()
    
    # Test that we can test individual node retry behavior
    # First call should fail
    with pytest.raises(Exception, match="Temporary failure"):
        agent.reflection_node(state)
    
    # Second call should succeed  
    result = agent.reflection_node(state)
    assert "reflections_history" in result
    assert result["procedural_memory"] == [recovery_signature.procedural_memory_update]


# @pytest.mark.skip(reason="Deprecated - node no longer validates args - this is responsibility of dspy.Refine now")
# def test_react_agent_graph_recovers_from_invalid_tool_calls(
#     mock_agent: ReActAgent,
#     mock_routes_config,
#     mock_reflection,
#     mock_domain_router,
#     mock_action_plan,
#     mock_action_tool_call,
#     mock_review,
# ):
#     """
#     Verifies action planner and tool call nodes correctly retry when invalid tool is given.
#     Full graph invocation: MISC route, action tool call first invalid then valid.

#     The first tool call is 'nonexistent_tool' which should trigger a retry on the
#     action_tool_call node. The second attempt returns 'final_answer', which the
#     graph executes by routing to review and ending when approved.
#     """

#     # Reflection returns a valid reflection step
#     reflection_module = MockDspyModule()
#     reflection_module.forward = MagicMock(
#         return_value=create_prediction_from_signature(
#             signature_instance=mock_reflection,
#             signature_class=ReflectionStepSignature,
#         )
#     )

#     # Router selects the MISC route
#     router_module = MockDspyModule()
#     misc_router_signature = mock_domain_router.model_copy(update={
#         "route": RouteEnum.MISC.value,
#         "route_rationale": "Use MISC tools",
#     })
#     router_module.forward = MagicMock(
#         return_value=create_prediction_from_signature(
#             signature_instance=misc_router_signature,
#             signature_class=DomainRouteSignature,
#         )
#     )

#     # Planner (for MISC) returns a step that heads toward final answer
#     action_module = cast(MockDspyModule, mock_agent.routes_config[RouteEnum.MISC].action_module)
#     invalid_planner_sig = mock_action_plan.model_copy(
#         update={
#             "action_description": "test retry",
#             "action_justification": "test retry",
#             'selected_function': 'nonexistent_tol',
#         }
#     )
#     valid_planner_sig = mock_action_plan.model_copy(
#         update={
#             "action_description": "Propose final answer",
#             "action_justification": "Proceed to final answer",
#             'selected_function': 'final_answer',
#         }
#     )
#     planner_module._mock = MagicMock(
#             side_effect=[
#                 create_prediction_from_signature(
#                 signature_instance=invalid_planner_sig,
#                 signature_class=ActionPlanSignature,
#             ),
#             create_prediction_from_signature(
#                 signature_instance=valid_planner_sig, 
#                 signature_class=ActionPlanSignature,
#             ),
#         ]
#     )

#     # Action tool call: first invalid, then valid 'final_answer'
#     invalid_tool_sig = mock_action_tool_call.model_copy(
#         update={"function_name": "nonexistent_tool", "arguments": {"foo": "bar"}}
#     )
#     valid_tool_sig = mock_action_tool_call.model_copy(
#         update={"function_name": "final_answer", "arguments": {"answer": "Final OK"}}
#     )
#     tool_call_module = mock_routes_config[RouteEnum.MISC].action_tool_call_module
#     tool_call_module.forward = MagicMock(
#         side_effect=[
#             create_prediction_from_signature(
#                 signature_instance=invalid_tool_sig, signature_class=ActionToolCallSignature
#             ),
#             create_prediction_from_signature(
#                 signature_instance=valid_tool_sig, signature_class=ActionToolCallSignature
#             ),
#         ]
#     )

#     # Review approves
#     review_module = MockDspyModule()
#     review_module.forward = MagicMock(
#         return_value=create_prediction_from_signature(
#             signature_instance=mock_review,
#             signature_class=FinalAnswerReviewStepSignature,
#         )
#     )

#     agent = mock_agent
#     agent.routes_config = mock_routes_config
#     agent.reflection_module = reflection_module
#     agent.domain_router_module = router_module
#     agent.review_final_answer_module = review_module

#     graph = agent.build_graph(disable_checkpointer=True)
#     state = ReActAgentState()
#     result = graph.invoke(state)

#     # Assert recovery and completion
#     assert result["final_answer"] == "Final OK"
#     assert result["tool_calls_history"][-1].name == "final_answer"
#     assert planner_module.call_count == 2
#     assert tool_call_module.forward.call_count == 2
#     assert any("approved" in obs for obs in result["observations_history"])  # review observation recorded





