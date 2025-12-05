"""Tests for DSPy retry mechanism with AdapterParseError handling."""
import pytest
from unittest.mock import MagicMock
from dspy.utils.exceptions import AdapterParseError

from exo.graphs.react_agent import ReActAgent
from exo.models import ReActAgentState
from exo.models.signatures import ReflectionStepSignature
from tests.conftest import create_prediction_from_signature


class TestDspyRetryMechanism:
    """Test suite for retry_on_adapter_error utility in ReActAgent nodes."""
    
    def test_reflection_node_retries_on_adapter_parse_error(
        self, 
        mock_agent: ReActAgent, 
        mock_reflection: ReflectionStepSignature
    ):
        """
        Test that reflection_node retries on AdapterParseError with new rollout_id.
        
        Purpose: Verify retry mechanism works with cache bypass
        Tests:
        ✅ AdapterParseError triggers retry
        ✅ Module called multiple times (up to max_retries)
        ✅ Different rollout_id passed on each retry
        ✅ Success on retry returns correct result
        """
        # Setup state with some history
        state = ReActAgentState()
        state.procedural_memory = ["Previous learning"]
        state.observations_history = ["Previous observation"]
        
        # Create successful prediction for final attempt
        successful_prediction = create_prediction_from_signature(
            signature_instance=mock_reflection,
            signature_class=ReflectionStepSignature,
        )
        
        # Mock the reflection module to fail twice, then succeed
        call_count = 0
        rollout_ids_seen = []
        
        def mock_forward(**kwargs):
            nonlocal call_count
            call_count += 1
            
            # Capture rollout_id if present
            if 'config' in kwargs and 'rollout_id' in kwargs['config']:
                rollout_ids_seen.append(kwargs['config']['rollout_id'])
            
            # Fail on first two attempts
            if call_count <= 2:
                raise AdapterParseError(
                    adapter_name="ChatAdapter",
                    signature=ReflectionStepSignature, #type: ignore basedpyrightreportArgumentType
                    lm_response="Incomplete response...",
                    message="Mock incomplete LM response"
                )
            
            # Succeed on third attempt
            return successful_prediction
        
        mock_agent.reflection_module._mock.side_effect = mock_forward
        
        # Call reflection node - should succeed after retries
        result = mock_agent.reflection_node(state)
        
        # Verify retry mechanism worked
        assert call_count == 3, "Module should be called 3 times (2 failures + 1 success)"
        
        # Verify rollout_ids were passed and different on each attempt
        assert len(rollout_ids_seen) == 3, "rollout_id should be passed on all attempts"
        assert rollout_ids_seen[0] != rollout_ids_seen[1], "rollout_id should differ between retries"
        assert rollout_ids_seen[1] != rollout_ids_seen[2], "rollout_id should differ between retries"
        
        # Verify result structure is correct after retry
        assert "reflections_history" in result
        assert "procedural_memory" in result
        assert len(result["reflections_history"]) == 1
        assert mock_reflection.procedural_memory_update in result["procedural_memory"]
        
        # Verify the reflection module was called 3 times
        assert mock_agent.reflection_module._mock.call_count == 3
    
    def test_reflection_node_fails_after_max_retries(
        self,
        mock_agent: ReActAgent,
        mock_reflection: ReflectionStepSignature
    ):
        """
        Test that reflection_node raises AdapterParseError after exhausting retries.
        
        Purpose: Verify retry mechanism doesn't retry forever
        Tests:
        ✅ AdapterParseError raised after max_retries (3)
        ✅ Module called exactly max_retries times
        ✅ Error message preserved
        """
        # Setup state
        state = ReActAgentState()
        state.procedural_memory = ["Previous learning"]
        state.observations_history = ["Previous observation"]
        
        # Mock the reflection module to always fail
        error_message = "Mock persistent parse error"
        parse_error = AdapterParseError(
            adapter_name="ChatAdapter",
            signature=ReflectionStepSignature, #type: ignore basedpyrightreportArgumentType
            lm_response="Incomplete response...",
            message=error_message
        )
        mock_agent.reflection_module._mock.side_effect = parse_error
        
        # Call reflection node - should raise after 3 attempts
        with pytest.raises(AdapterParseError) as exc_info:
            mock_agent.reflection_node(state)
        
        # Verify error message preserved
        assert error_message in str(exc_info.value)
        
        # Verify module was called exactly 3 times (max_retries)
        assert mock_agent.reflection_module._mock.call_count == 3
    
    def test_reflection_node_succeeds_on_first_attempt(
        self,
        mock_agent: ReActAgent,
        mock_reflection: ReflectionStepSignature
    ):
        """
        Test that reflection_node works normally when no error occurs.
        
        Purpose: Verify retry mechanism doesn't interfere with normal operation
        Tests:
        ✅ Module called only once when successful
        ✅ rollout_id still passed on first attempt
        ✅ Result structure correct
        """
        # Setup state
        state = ReActAgentState()
        state.procedural_memory = ["Previous learning"]
        state.observations_history = ["Previous observation"]
        
        # Create successful prediction
        successful_prediction = create_prediction_from_signature(
            signature_instance=mock_reflection,
            signature_class=ReflectionStepSignature,
        )
        
        rollout_ids_seen = []
        
        def mock_forward(**kwargs):
            if 'config' in kwargs and 'rollout_id' in kwargs['config']:
                rollout_ids_seen.append(kwargs['config']['rollout_id'])
            return successful_prediction
        
        mock_agent.reflection_module._mock.side_effect = mock_forward
        
        # Call reflection node - should succeed immediately
        result = mock_agent.reflection_node(state)
        
        # Verify module called only once
        assert mock_agent.reflection_module._mock.call_count == 1
        
        # Verify rollout_id was passed even on successful first attempt
        assert len(rollout_ids_seen) == 1, "rollout_id should be passed even on success"
        
        # Verify result structure
        assert "reflections_history" in result
        assert "procedural_memory" in result

