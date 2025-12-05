import dspy
from typing import List, Optional

from exo.models.base import ToolCall, HistoryItem
from typing import Dict, Any


class ReflectionStepSignature(dspy.Signature):
    """
    DSPy Signature for the agent's reflection step.
    The 'instructions' for the LLM call will be provided separately when using this signature
    via the dspy.ChainOfThought(..., instructions=...).

    Inputs:
        query: str, The query or task the agent is trying to accomplish.
        context: str, Any additional context for the query.
        history: List[HistoryItem], The history of the agent through the task so far.
        previous_observation_summary: Optional[str], The previous reflection's observation summary.
        procedural_memory: List[str], Accumulated learnings of how to perform actions more successfully.
        previous_facts: Optional[List[str]], The previous reflection's facts list.
        previous_constraints: Optional[List[str]], The previous reflection's constraints list.
        previous_open_questions: Optional[List[str]], The previous reflection's open questions list.
        previous_assumptions: Optional[List[str]], The previous reflection's assumptions list.
        previous_working_plan: Optional[str], The previous step's working plan.
        previous_action_description: Optional[str], The previous step's selected action.
        previous_action_justification: Optional[str], The previous step's action justification.
        previous_action: ToolCall, The previous action taken.
        latest_observation: Optional[str], The output/observation from the previous action's tool execution.

    Outputs:
        observation_summary: str, Summary of the latest observation, including last action's effect, key details, and whether it was successful.
        procedural_memory_update: Optional[str], One actionable insight to add to procedural memory.
        facts: List[str], Complete, current list of verified facts.
        constraints: List[str], Limitations, requirements, or boundary conditions for the query.
        open_questions: List[str], Unresolved questions that should be investigated.
        assumptions: List[str], Working beliefs that need to be verified.
    """
    # QUERY INPUTS:
    query: str = dspy.InputField(
        desc="The top level query."
    )
    context: str = dspy.InputField(
        desc="Any additional context for the query."
    )
    # HISTORY:
    history: List[HistoryItem] = dspy.InputField(
        desc="The history of the agent through the task so far."
    )
    # PREVIOUS REFLECTION:
    previous_observation_summary: Optional[str] = dspy.InputField(
        desc="The previous reflection's observation summary."
    )
    procedural_memory: List[str] = dspy.InputField(
        desc="Accumulated learnings of how to perform actions more successfully."
    )
    previous_facts: Optional[List[str]] = dspy.InputField(
        desc="The previous reflection's facts list."
    )
    previous_constraints: Optional[List[str]] = dspy.InputField(
        desc="The previous reflection's constraints list."
    )
    previous_open_questions: Optional[List[str]] = dspy.InputField(
        desc="The previous reflection's open questions list."
    )
    previous_assumptions: Optional[List[str]] = dspy.InputField(
        desc="The previous reflection's assumptions list."
    )
    # PREVIOUS ACTION:
    previous_working_plan: Optional[str] = dspy.InputField(
        desc="The previous step's working plan."
    )
    previous_action_description: Optional[str] = dspy.InputField(
        desc="The previous step's selected action."
    )
    previous_action_justification: Optional[str] = dspy.InputField(
        desc="The previous step's action justification."
    )
    previous_action: Optional[ToolCall] = dspy.InputField(
        desc="The previous action taken."
    )
    # LATEST OBSERVATION:
    latest_observation: Optional[str] = dspy.InputField(
        desc="The output / observation from the previous action's tool execution."
    )
    # OUTPUTS:
    observation_summary: str = dspy.OutputField(
        desc="A summary of the latest observation, including last action's effect, key details, what was learned, whether the last action was successful, any failures, anything unexpected, etc."
    )
    procedural_memory_update: Optional[str] = dspy.OutputField(
        desc="(Optional) One specific, actionable insight from this step that would help with similar tasks. Will be added to procedural memory."
    )
    facts: List[str] = dspy.OutputField(
        desc="Complete, current list of verified facts."
    )
    constraints: List[str] = dspy.OutputField(
        desc="Constraints for the query."
    )
    open_questions: List[str] = dspy.OutputField(
        desc="Open questions that should be investigated."
    )
    assumptions: List[str] = dspy.OutputField(
        desc="Assumptions that are not yet verified."
    )

    def to_output_json(self):
        output_fields = {
            'facts',
            'constraints',
            'open_questions',
            'assumptions',
            'observation_summary',
            'procedural_memory_update',
        }

        return self.model_dump_json(indent=2, include=output_fields)
    
    @classmethod
    def from_inputs_and_prediction(cls, inputs: dict, prediction: dspy.Prediction) -> 'ReflectionStepSignature':
        """Create ReflectionStepSignature from dspy.Prediction."""
        return cls(**inputs, **prediction.toDict())


class DomainRouteSignature(dspy.Signature):
    """
    Routes to Domain Module / Tool Group

    Inputs:
        query: str, The user's top level query.
        context: str, Additional context for the query.
        available_routes: List[str], The list of available routes.
        history: List[HistoryItem], Recent history items.
        previous_route: Optional[str], Last route taken.
        previous_route_rationale: Optional[str], Rationale for last route taken.
        latest_observation: Optional[str], Output of last action taken.
        observation_summary: Optional[str], Summary of last action's output.
        procedural_memory: List[str], Accumulated learnings of how to perform actions more successfully.
        facts: List[str], Complete, current list of verified facts.
        constraints: List[str], Limitations, requirements, or boundary conditions for the query.
        open_questions: List[str], Unresolved questions that should be investigated.
        assumptions: List[str], Working beliefs that need to be verified.
        
    Outputs:
        route: str, Route selected from available route options to take next.
        route_rationale: str, Rationale for the route selection.
    """
    # QUERY INPUTS:
    query: str = dspy.InputField(desc="The user's top level query.")
    context: str = dspy.InputField(desc="Additional context for the query.")
    # ROUTES:
    available_routes: List[dict] = dspy.InputField(
        desc="The list of available routes."
    )
    # HISTORY:
    history: List[HistoryItem] = dspy.InputField(desc="Recent history items.")
    # the only step before this is reflection, so any previous outputs, etc are in history already
    
    # LATEST REFLECTION:
    observation_summary: Optional[str] = dspy.InputField(desc="Summary of last action's output")
    procedural_memory: List[str] = dspy.InputField(
        desc="Accumulated learnings of how to perform actions more successfully.",
    )
    facts: List[str] = dspy.InputField(
        desc="Complete, current list of verified facts."
    )
    constraints: List[str] = dspy.InputField(
        desc="Limitations, requirements, or boundary conditions for the query."
    )
    open_questions: List[str] = dspy.InputField(
        desc="Unresolved questions that should be investigated."
    )
    assumptions: List[str] = dspy.InputField(
        desc="Working beliefs that need to be verified."
    )
    # OUTPUTS:
    route: str = dspy.OutputField(desc="Route selected from route options to take next")
    route_rationale: str = dspy.OutputField(desc="Rationale for the route selection.")

    def to_output_json(self):
        output_fields = {
            'route',
            'route_rationale',
        }
        return self.model_dump_json(indent=2, include=output_fields)


# class ActionPlanSignature(dspy.Signature):
#     """
#     Forms high level plan and describes next action

#     Inputs:
#         query: str, The user's top level query.
#         context: str, Additional context for the query.
#         available_functions: List[dict], The list of available functions.
#         history: List[HistoryItem], Recent history items.
        
#         previous_action_description: Optional[str], Description of last action taken.
#         previous_action_justification: Optional[str], Justification for last action taken.
#         latest_observation: Optional[str], Output of last action taken.
#         observation_summary: Optional[str], Summary of last action's output.
#         procedural_memory: List[str], Accumulated learnings of how to perform actions more successfully.
#         facts: List[str], Complete, current list of verified facts.
#         constraints: List[str], Limitations, requirements, or boundary conditions for the query.
#         open_questions: List[str], Unresolved questions that should be investigated.
#         assumptions: List[str], Working beliefs that need to be verified.

#         working_plan: str, A high level plan of what types of actions are needed to complete the query.
#         route_rationale: str, Rationale for the route selection.

#     Outputs:
        
#         action_description: str, Description of what action should be taken next, including any key details.
#         action_justification: str, An explanation of why the described action was chosen and how it fits into the working plan.
#     """
#     # QUERY INPUTS:
#     query: str = dspy.InputField(desc="The user's top level query.")
#     context: str = dspy.InputField(desc="Additional context for the query.")
#     # TOOLS:
#     available_functions: List[dict] = dspy.InputField(
#         desc="The list of available functions."
#     )
#     # HISTORY:
#     history: List[HistoryItem] = dspy.InputField(desc="Recent history items.")

#     # LATEST OBSERVATION:
#     latest_observation: Optional[str] = dspy.InputField(desc="Output of last action taken")
#     # LATEST REFLECTION:
#     observation_summary: Optional[str] = dspy.InputField(desc="Summary of last action's output")
#     procedural_memory: List[str] = dspy.InputField(
#         desc="Accumulated learnings of how to perform actions more successfully."
#     )
#     facts: List[str] = dspy.InputField(
#         desc="Complete, current list of verified facts."
#     )
#     constraints: List[str] = dspy.InputField(
#         desc="Limitations, requirements, or boundary conditions for the query."
#     )
#     open_questions: List[str] = dspy.InputField(
#         desc="Unresolved questions that should be investigated."
#     )
#     assumptions: List[str] = dspy.InputField(
#         desc="Working beliefs that need to be verified."
#     )
#     # domain router:
#     working_plan: str = dspy.InputField(
#         desc="A high level plan of what types of actions are needed to complete the query."
#     )
#     route_rationale: str = dspy.InputField(
#         desc="Rationale for the route selection."
#     )
#     # OUTPUTS:
#     action_description: str = dspy.OutputField(
#         desc="Description of what action should be taken next, including any key details."
#     )
#     action_justification: str = dspy.OutputField(
#         desc="An explanation of why the described action was chosen, how it fits into the working plan, and what the expected result is."
#     )
#     selected_function: str = dspy.OutputField(
#         desc="The name of the function to call, selected from the available_functions list."
#     )

#     def to_output_json(self):
#         output_fields = {
#             'action_description',
#             'action_justification',
#             'selected_function',
#         }
#         return self.model_dump_json(indent=2, include=output_fields)


# class ActionToolCallSignature(dspy.Signature):
#     """
#     DSPy Signature for the agent's action tool call.
#     The 'instructions' for the LLM call will be provided separately
#     via the dspy.ChainOfThought(..., instructions=...).

#     Inputs:
#         available_functions: List[dict], The list of available functions that the agent can use.
#         previous_function_name: Optional[str], The previous function name.
#         previous_arguments: Optional[Dict[str, Any]], The previous function arguments.
#         latest_observation: Optional[str], Previous action's output.
#         observation_summary: str, Summary of the observation.
#         procedural_memory: List[str], Accumulated learnings of how to perform actions more successfully.
#         action_description: str, Description of what action should be taken next.
#         action_justification: str, Justification for the action.
#         planner_selected_function: str, Function selected by the action planner, if any.

#     Outputs:
#         function_name: str, Name of the function to be called.
#         arguments: Dict[str, Any], Arguments for the function to be called.
#     """
#     available_functions: List[dict] = dspy.InputField(
#         desc="List of available functions."
#     )
#     # commenting out history to keep action focused on immediate next step
#     # PREVIOUS ACTION:
#     previous_function_name: Optional[str] = dspy.InputField(
#         desc="The previous function name."
#     )
#     previous_arguments: Optional[Dict[str, Any]] = dspy.InputField(
#         desc="The previous function arguments."
#     )
#     # LATEST OBSERVATION:
#     latest_observation: Optional[str] = dspy.InputField(
#         desc="Previous action's output."
#     )
#     # LATEST REFLECTION:
#     observation_summary: str = dspy.InputField(
#         desc="Summary of the observation."
#     )
#     procedural_memory: List[str] = dspy.InputField(
#         desc="Accumulated learnings of how to perform actions more successfully."
#     )
#     # ACTION ROUTER OUTPUT
#     action_description: str = dspy.InputField(
#         desc="Description of what action should be taken next."
#     )
#     action_justification: str = dspy.InputField(
#         desc="Justification for the action."
#     )
#     planner_selected_function: str = dspy.InputField(
#         desc="Function selected by the action planner, if any. Should be prioritized if provided."
#     )
#     # OUTPUTS:
#     function_name: str = dspy.OutputField(
#         desc="Name of the function to be called."
#     )
#     arguments: Dict[str, Any] = dspy.OutputField(
#         desc="Arguments for the function to be called."
#     )

#     def to_output_json(self):
#         output_fields = {
#             'function_name',
#             'arguments',
#         }
        
#         return self.model_dump_json(indent=2, include=output_fields)
    
#     @classmethod
#     def from_inputs_and_prediction(cls, inputs: dict, prediction: dspy.Prediction) -> 'ActionToolCallSignature':
#         """Create ActionToolCallSignature from dspy.Prediction."""
#         return cls(**inputs, **prediction.toDict())


class ActionSignature(dspy.Signature):
    """
    Consolidated action planning and tool call signature.
    
    Combines strategic reasoning about what action to take with tactical execution
    of the tool call. This allows domain-specific modules to directly generate
    specialized arguments (e.g., code specialists writing actual code, web specialists
    crafting search queries) rather than requiring a separate generic tool call step.
    
    Inputs:
        # Core query context
        query: str, The user's top level query.
        context: str, Additional context for the query.
        
        # Available tools for this route
        available_functions: List[dict], The list of available functions for the current route.
        
        # Agent history
        history: List[HistoryItem], Recent history items from previous cycles.
        
        # Previous action context (from last cycle)
        previous_action_description: Optional[str], Natural language description of the last action.
        previous_action_justification: Optional[str], Justification for the last action.
        previous_function_name: Optional[str], The name of the last function called.
        previous_arguments: Optional[Dict[str, Any]], The arguments of the last function call.
        
        # Latest observation (from tool execution)
        latest_observation: Optional[str], Raw output from the last tool execution.
        
        # Reflection outputs (agent's understanding of current state)
        observation_summary: Optional[str], Summary of the latest observation from reflection.
        procedural_memory: List[str], Accumulated learnings about how to perform actions successfully.
        facts: List[str], Complete, current list of verified facts.
        constraints: List[str], Limitations, requirements, or boundary conditions.
        open_questions: List[str], Unresolved questions that should be investigated.
        assumptions: List[str], Working beliefs that need to be verified.
        
        # Router outputs (strategic direction)
        route_rationale: str, Rationale for the current route selection.
        
        # Previous working plan
        previous_working_plan: Optional[str], The previous step's working plan.
    
    Outputs:
        working_plan: str, A high level plan of what types of actions are needed to complete the query.
        action_description: str, Natural language description of the action being taken (for logging and history).
        action_justification: str, Explanation of why this action was chosen and how it advances the working plan.
        function_name: str, The name of the function to call from available_functions.
        arguments: Dict[str, Any], Complete arguments for the function call with all required parameters.
    """
    # QUERY INPUTS
    query: str = dspy.InputField(
        desc="The user's top level query."
    )
    context: str = dspy.InputField(
        desc="Additional context for the query."
    )
    
    # AVAILABLE TOOLS
    available_functions: List[dict] = dspy.InputField(
        desc="The list of available functions for the current route."
    )
    
    # HISTORY
    history: List[HistoryItem] = dspy.InputField(
        desc="Recent history items from previous cycles."
    )
    
    # PREVIOUS ACTION CONTEXT
    previous_action_description: Optional[str] = dspy.InputField(
        desc="Natural language description of the last action taken."
    )
    previous_action_justification: Optional[str] = dspy.InputField(
        desc="Justification for the last action taken."
    )
    previous_function_name: Optional[str] = dspy.InputField(
        desc="The name of the last function called."
    )
    previous_arguments: Optional[Dict[str, Any]] = dspy.InputField(
        desc="The arguments of the last function call."
    )
    
    # LATEST OBSERVATION
    latest_observation: Optional[str] = dspy.InputField(
        desc="Raw output from the last tool execution."
    )
    
    # REFLECTION OUTPUTS (current understanding)
    observation_summary: Optional[str] = dspy.InputField(
        desc="Summary of the latest observation from reflection."
    )
    procedural_memory: List[str] = dspy.InputField(
        desc="Accumulated learnings about how to perform actions successfully."
    )
    facts: List[str] = dspy.InputField(
        desc="Complete, current list of verified facts."
    )
    constraints: List[str] = dspy.InputField(
        desc="Limitations, requirements, or boundary conditions."
    )
    open_questions: List[str] = dspy.InputField(
        desc="Unresolved questions that should be investigated."
    )
    assumptions: List[str] = dspy.InputField(
        desc="Working beliefs that need to be verified."
    )
    
    # ROUTER OUTPUTS (strategic direction)
    route_rationale: str = dspy.InputField(
        desc="Rationale for the current route selection."
    )
    
    # PREVIOUS WORKING PLAN
    previous_working_plan: Optional[str] = dspy.InputField(
        desc="The previous step's working plan."
    )
    
    # OUTPUTS
    working_plan: str = dspy.OutputField(
        desc="A high level plan of what types of actions are needed to complete the query."
    )
    action_description: str = dspy.OutputField(
        desc="Natural language description of the action being taken (for logging and history)."
    )
    action_justification: str = dspy.OutputField(
        desc="Explanation of why this action was chosen and how it advances the working plan."
    )
    function_name: str = dspy.OutputField(
        desc="The name of the function to call from available_functions."
    )
    arguments: Dict[str, Any] = dspy.OutputField(
        desc="Complete arguments for the function call with all required parameters."
    )
    
    def to_output_json(self) -> str:
        """Return JSON string of output fields only."""
        output_fields = {
            'working_plan',
            'action_description',
            'action_justification',
            'function_name',
            'arguments',
        }
        return self.model_dump_json(indent=2, include=output_fields)
    
    @classmethod
    def from_inputs_and_prediction(cls, inputs: dict, prediction: dspy.Prediction) -> 'ActionSignature':
        """Create ActionSignature from inputs dict and dspy.Prediction."""
        return cls(**inputs, **prediction.toDict())


class FinalAnswerReviewStepSignature(dspy.Signature):
    """
    DSPy Signature for LLM performing query-based final answer review.
    The LLM reviews an agent's answer based on an initial query and context.
    
    Inputs:
        proposed_final_answer: str, The proposed final answer.
        query: str, The task or query `proposed_final_answer` is intended to answer.
        context: str, Any additional context for the query.
        history: List[HistoryItem], History of agent's observations, reflections, and actions.
    Outputs:
        approved: bool, Whether the answer is approved
        explanation: str, Detailed explanation of the review decision
    """
    proposed_final_answer: Any = dspy.InputField(
        desc="The proposed final answer."
    )
    query: str = dspy.InputField(
        desc="The query `proposed_final_answer` is intended to answer."
    )
    context: str = dspy.InputField(
        desc="Any additional context for the query."
    )
    history: List[HistoryItem] = dspy.InputField(
        desc="History of agent's observations, reflections, and actions."
    )
    # OUTPUTS
    approved: bool = dspy.OutputField(
        desc="Whether the answer is approved"
    )
    explanation: str = dspy.OutputField(
        desc="Detailed explanation of the review decision"
    )
    def to_output_json(self):
        output_fields = {
            'approved',
            'explanation',
        }
        
        return self.model_dump_json(indent=2, include=output_fields)
    
    @classmethod
    def from_inputs_and_prediction(cls, inputs: dict, prediction: dspy.Prediction) -> 'FinalAnswerReviewStepSignature':
        """Create FinalAnswerReviewStepSignature from dspy.Prediction."""
        return cls(**inputs, **prediction.toDict())


