"""ReAct agent module for executing multi-step reasoning with tool use in Lang Graph."""
from langgraph.graph.state import CompiledStateGraph
import logging
from typing import List, Dict, Any, Literal, Optional, cast
import pydantic

from exo.models import ReActAgentState
from langgraph.graph import StateGraph, END, START
from langgraph.types import RetryPolicy, Command
from exo.utils.graph_utils import retry_on, safely_get_config
from exo.utils.dspy_utils import retry_on_adapter_error
from exo.graphs.code_interpreter import CodeInterpreterConnection
from textwrap import dedent
import dspy
from exo.models.signatures import (
    ReflectionStepSignature,
    DomainRouteSignature,
    ActionSignature,
    FinalAnswerReviewStepSignature,
)
from exo.models.base import ToolCall, HistoryItem, RouteEnum, FinalAnswerReviewResult
from exo.route_config import ReactAgentModuleRouteConfig
from exo.utils.tool_utils import format_tool_as_litellm_function_call, validate_and_parse_args, coerce_none_like_strings
from exo.tools.web.browser_use_adapter import BrowserUseAdapter
from exo.utils.str_utils import truncate_str, recursively_truncate_strings
import uuid
import json
import os

import traceback

logger = logging.getLogger(__name__)


def build_complete_history_items(state: ReActAgentState) -> List[HistoryItem]:
    """Build HistoryItem list from complete cycles only, excluding incomplete cycles."""
    if not (state.reflections_history and state.router_history and state.actions_history):
        return []
    
    # Find minimum count to ensure we only include complete cycles
    min_count = min(
        len(state.reflections_history),
        len(state.router_history), 
        len(state.actions_history)
    )
    
    history_items: List[HistoryItem] = []
    for i in range(min_count):
        try:
            history_items.append(HistoryItem(
                observation_summary=state.reflections_history[i].observation_summary,
                working_plan=state.actions_history[i].working_plan,
                selected_route=state.router_history[i].route,
                route_rationale=state.router_history[i].route_rationale,
                action_description=state.actions_history[i].action_description,
                action_justification=state.actions_history[i].action_justification,
            ))
        except Exception:
            break
    
    return history_items


def handle_describe_call(
    node_id: str,
    tool_call_name: Literal["describe_image", "describe_audio", "describe_pdf"], 
    url_or_path: str, 
    state: ReActAgentState,
    query: str,
    context: str,
    *,
    browser_use_adapter: BrowserUseAdapter,
    describe_image_module: dspy.Module,
    describe_audio_module: dspy.Module,
    describe_pdf_module: dspy.Module,
) -> str:
    """Fetch media data via browser.fetch_binary and return a description string.

    Expects browser.fetch_binary to return a normalized BinaryFetchResult. For media types,
    bytes are taken from ``result.bytes`` (kind="resource" or kind="download"). If the
    result is a document, callers should first navigate to the media URL.
    """
    """Handle describe tool calls by using the appropriate describe module with agent context."""
    from exo.utils.describe_tool_utils import fetch_and_validate_media, get_expected_mime_prefix

    expected_prefix = get_expected_mime_prefix(tool_call_name)
    
    # Fetch and validate media using shared helper
    file_path = fetch_and_validate_media(
        url_or_path=url_or_path,
        browser_use_adapter=browser_use_adapter,
        expected_mime_prefix=expected_prefix,
        node_id=node_id,
    )

    # load the media from file
    if tool_call_name == "describe_image":
        media_input = dspy.Image.from_file(file_path)
    elif tool_call_name == "describe_audio":
        media_input = dspy.Audio.from_file(file_path)
    elif tool_call_name == "describe_pdf":
        media_input = dspy.Image.from_file(file_path)  # PDFs handled as images
    else:
        raise ValueError(f"Unknown describe tool: {tool_call_name}")

    # Gather agent context - same as reflection node
    last_reflection: Optional[ReflectionStepSignature] = state.reflections_history[-1] if state.reflections_history else None
    
    # Prepare inputs for describe module
    inputs: dict[str, Any] = dict(
        query=query,
        context=context,
        previous_observation_summary=(last_reflection.observation_summary if last_reflection else None),
        procedural_memory=state.procedural_memory,
        previous_facts=(last_reflection.facts if last_reflection else None),
        previous_constraints=(last_reflection.constraints if last_reflection else None),
        previous_open_questions=(last_reflection.open_questions if last_reflection else None),
        previous_assumptions=(last_reflection.assumptions if last_reflection else None),
        previous_working_plan=(state.actions_history[-1].working_plan if state.actions_history else None),
        previous_action_description=(state.actions_history[-1].action_description if state.actions_history else None),
        previous_action_justification=(state.actions_history[-1].action_justification if state.actions_history else None),
    )

    # Add the media input based on tool type
    if tool_call_name == "describe_image":
        inputs["image"] = media_input
        describe_module = describe_image_module
    elif tool_call_name == "describe_audio":
        inputs["audio"] = media_input
        describe_module = describe_audio_module
    elif tool_call_name == "describe_pdf":
        inputs["pdf"] = media_input
        describe_module = describe_pdf_module
    else:
        raise ValueError(f"Unknown describe tool: {tool_call_name}")

    # Call the appropriate describe module
    logger.info(f"{node_id}: Calling {tool_call_name} module with agent context for: {url_or_path}")
    
    try:
        # Retry on AdapterParseError with unique rollout_id to bypass cache
        description_prediction = retry_on_adapter_error(
            lambda **kw: describe_module(**inputs, **kw),
            max_retries=3
        )
        description = description_prediction.description
        
        logger.info(f"{node_id}: {tool_call_name}: {url_or_path}\nDescription: {description}")
        
        return str(description)
    except Exception as e:
        logger.error(f"{node_id}: Error in {tool_call_name} module: {e}")
        raise


class ReActAgent:
    """ReAct agent class for executing multi-step reasoning with tool use in Lang Graph.
    
    Flow: reflection -> router -> action (consolidated) -> tool executor (observation) -> reflection.
    Code execution is only through the `code` tool.
    """

    query: str
    context: str
    reflection_module: dspy.Module
    routes_config: Dict[RouteEnum, ReactAgentModuleRouteConfig]
    domain_router_module: dspy.Module
    # DISABLED: review_final_answer_module: dspy.Module
    locals: Optional[Dict[str, Any]]
    browser_use_adapter: BrowserUseAdapter
    describe_image_module: dspy.Module
    describe_audio_module: dspy.Module
    describe_pdf_module: dspy.Module
    
    def __init__(
        self,
        query: str,
        context: str,
        reflection_module: dspy.Module,
        routes_config: Dict[RouteEnum, ReactAgentModuleRouteConfig],
        domain_router_module: dspy.Module,
        # DISABLED: review_final_answer_module: dspy.Module,
        describe_image_module: dspy.Module,
        describe_audio_module: dspy.Module,
        describe_pdf_module: dspy.Module,
        browser_use_adapter: BrowserUseAdapter,
        locals: Optional[Dict[str, Any]] = None,
        node_id: Optional[str] = None,
    ):
        self.query = query
        self.context = context
        self.reflection_module = reflection_module
        self.routes_config = routes_config
        self.domain_router_module = domain_router_module
        # DISABLED: self.review_final_answer_module = review_final_answer_module
        self.locals = locals or {}
        self.describe_image_module = describe_image_module
        self.describe_audio_module = describe_audio_module
        self.describe_pdf_module = describe_pdf_module
        # Initialize node_id and other setup
        self.node_id = node_id or f"task_agent_{str(uuid.uuid4())[:4]}"
        
        # Create and initialize the code interpreter connection for code_execute tool
        self.code_interpreter = CodeInterpreterConnection(
            preload_variables={
                "__name__": "__main__",
                **self.locals,
            })
        
        self.browser_use_adapter = browser_use_adapter
        # Swap placeholder browser_use tools with real implementations bound to this adapter
        # Create a task-specific routes_config with real browser tools
        real_browser_tools = self.browser_use_adapter.create_sync_tools()
        
        routes_config_for_task = {}
        for route, route_config in routes_config.items():
            if route == RouteEnum.BROWSER_USE:
                # swap placeholder browser_use tools with real implementations
                # IMPORTANT: tool_map needs to be a new dict so that every agent has separate references to real_browser_tools
                tool_map = {
                    **route_config.tool_map, 
                    **real_browser_tools,
                    }
                
                # Create new route config with real browser tools for this task
                routes_config_for_task[route] = ReactAgentModuleRouteConfig(
                    route=route,
                    tool_map=tool_map,
                    action_module=route_config.action_module,  # Same action module (for optimization)
                )
                logger.info(f"{self.node_id}: Created BROWSER_USE route config with {len(tool_map)} real tools")
            else:
                # Other routes: use as-is (no changes needed)
                routes_config_for_task[route] = route_config
        
        # Use task-specific routes_config with real browser tools
        self.routes_config = routes_config_for_task


    def reflection_node(self, state: ReActAgentState):
        """Route-independent reflection that accumulates procedural memory."""
        logger.info(f"{self.node_id}: reflection_node: Starting reflection. Total reflections so far: {len(state.reflections_history)}")

        last_domain_router: Optional[DomainRouteSignature] = state.router_history[-1] if state.router_history else None
        last_reflection: Optional[ReflectionStepSignature] = state.reflections_history[-1] if state.reflections_history else None
        last_action: Optional[ActionSignature] = state.actions_history[-1] if state.actions_history else None
        last_tool_call: Optional[ToolCall] = state.tool_calls_history[-1] if state.tool_calls_history else None
        
        last_observation: Optional[str] = state.observations_history[-1] if state.observations_history else None
        
        # Use helper function to build complete history (excluding current incomplete cycle)
        history_items = build_complete_history_items(state)

        truncate_len = 1000
        len_last_observation = len(last_observation or '')
        logger.info(dedent(f"""
            {self.node_id}: reflection_node:
            Last observation:
            {(last_observation or '')[:truncate_len]}{f'... (truncated {len_last_observation - truncate_len} chars)' if len_last_observation > truncate_len else ''}
        """))

        inputs = dict(
            query=self.query,
            context=self.context,
            history=history_items,
            previous_observation_summary=(last_reflection.observation_summary if last_reflection else None),
            procedural_memory=state.procedural_memory,
            previous_facts=(last_reflection.facts if last_reflection else None),
            previous_constraints=(last_reflection.constraints if last_reflection else None),
            previous_open_questions=(last_reflection.open_questions if last_reflection else None),
            previous_assumptions=(last_reflection.assumptions if last_reflection else None),
            previous_working_plan=(last_action.working_plan if last_action else None),
            previous_action_description=(last_action.action_description if last_action else None),
            previous_action_justification=(last_action.action_justification if last_action else None),
            previous_action=last_tool_call,
            latest_observation=last_observation,
        )

        # Retry on AdapterParseError with unique rollout_id to bypass cache
        reflection_prediction = retry_on_adapter_error(
            lambda **kw: self.reflection_module(**inputs, **kw),
            max_retries=3
        )
        reflection_step = ReflectionStepSignature.from_inputs_and_prediction(inputs=inputs, prediction=reflection_prediction)

        logger.info(f"{self.node_id}: reflection_node: New reflection output: \n```json\n{reflection_step.to_output_json()}\n```")

        update: Dict[str, Any] = {
            "reflections_history": [reflection_step],
        }

        if reflection_step.procedural_memory_update:
            update["procedural_memory"] = [reflection_step.procedural_memory_update]

        return update


    def domain_router_node(self, state: ReActAgentState) -> Dict[str, Any]:
        """DSPy module-based router to select route based on reflection and context."""
        logger.info(f"{self.node_id}: domain_router_node: Selecting route.")

        last_reflection: Optional[ReflectionStepSignature] = state.reflections_history[-1] if state.reflections_history else None
        latest_observation: Optional[str] = state.observations_history[-1] if state.observations_history else None

        # Use helper function to build complete history
        history_items = build_complete_history_items(state)
        history_items = history_items[-5:] if len(history_items) > 5 else history_items

        available_routes = [{
            "route": route_config.route.value,
            "functions": list(route_config.tool_map.keys())
        } for route_config in self.routes_config.values()]

        inputs = dict(
            query=self.query,
            context=self.context,
            available_routes=available_routes,
            history=history_items,
            previous_working_plan=(state.actions_history[-1].working_plan if state.actions_history else None),
            previous_route=(state.router_history[-1].route if state.router_history else None),
            previous_route_rationale=(state.router_history[-1].route_rationale if state.router_history else None),
            latest_observation=latest_observation,
            observation_summary=(last_reflection.observation_summary if last_reflection else None),
            procedural_memory=state.procedural_memory,
            facts=(last_reflection.facts if last_reflection else []),
            constraints=(last_reflection.constraints if last_reflection else []),
            open_questions=(last_reflection.open_questions if last_reflection else []),
            assumptions=(last_reflection.assumptions if last_reflection else []),
        )

        # Retry on AdapterParseError with unique rollout_id to bypass cache
        router_prediction = retry_on_adapter_error(
            lambda **kw: self.domain_router_module(**inputs, **kw),
            max_retries=3
        )
        
        router_step = DomainRouteSignature(**inputs, **router_prediction.toDict())
        selected_route = RouteEnum(router_step.route)
        
        logger.info(f"{self.node_id}: domain_router_node: DSPy chose route: {selected_route}")

        return {
            "router_history": [router_step],
        }


    def action_node(self, state: ReActAgentState) -> Dict[str, Any]:
        """Consolidated route-dependent action node (planning + tool call)."""
        logger.info(f"{self.node_id}: action_node: Planning action and constructing tool call.")

        if not state.reflections_history:
            raise ValueError(f"{self.node_id}: action_node: No reflection history found. Cannot proceed to action.")

        last_reflection: ReflectionStepSignature = state.reflections_history[-1]
        last_observation: Optional[str] = state.observations_history[-1] if state.observations_history else None
        last_domain_router: Optional[DomainRouteSignature] = state.router_history[-1] if state.router_history else None
        last_tool_call: Optional[ToolCall] = state.tool_calls_history[-1] if state.tool_calls_history else None

        # Use helper function to build complete history
        history_items = build_complete_history_items(state)
        # Limit history_items to the last 5 items (if available)
        history_items = history_items[-5:] if len(history_items) > 5 else history_items

        route = RouteEnum(state.router_history[-1].route)
        route_tools = self.routes_config[route].tool_map
        
        available_functions = [format_tool_as_litellm_function_call(tool) for tool in route_tools.values()]

        # Consolidated inputs for ActionSignature
        inputs = dict(
            query=self.query,
            context=self.context,
            available_functions=available_functions,
            history=history_items,
            previous_working_plan=(state.actions_history[-1].working_plan if state.actions_history else None),
            previous_action_description=(state.actions_history[-1].action_description if state.actions_history else None),
            previous_action_justification=(state.actions_history[-1].action_justification if state.actions_history else None),
            previous_function_name=(last_tool_call.name if last_tool_call else None),
            previous_arguments=(last_tool_call.arguments if last_tool_call else None),
            latest_observation=last_observation,
            observation_summary=last_reflection.observation_summary,
            procedural_memory=state.procedural_memory,
            facts=last_reflection.facts,
            constraints=last_reflection.constraints,
            open_questions=last_reflection.open_questions,
            assumptions=last_reflection.assumptions,
            route_rationale=(last_domain_router.route_rationale if last_domain_router else None),
        )

        # Get route-specific action module
        route_config = self.routes_config.get(route)
        if not route_config or not route_config.action_module:
            raise ValueError(f"{self.node_id}: action_node: No action module found for route {route}")
        
        action_module = route_config.action_module
        # Retry on AdapterParseError with unique rollout_id to bypass cache
        action_prediction = retry_on_adapter_error(
            lambda **kw: action_module(**inputs, **kw),
            max_retries=3
        )
        action_step = ActionSignature.from_inputs_and_prediction(inputs=inputs, prediction=action_prediction)

        logger.info(f"{self.node_id}: action_node: output: \n```json\n{action_step.to_output_json()}\n```")

        # Create ToolCall from action output
        # I don't *think* I need the tool call description. which means I don't need selected_tool
        # which means I don't need to attempt to access the tool from the named function
        # which means if it isn't in there, can throw in the tool executor node

        # selected_tool = route_tools[action_step.function_name]
        tool_call_arguments = coerce_none_like_strings(action_step.arguments)

        tool_call = ToolCall(
            name=action_step.function_name,
            arguments=tool_call_arguments,
            # description=selected_tool.desc,
        )

        return {
            "actions_history": [action_step],
            "tool_calls_history": [tool_call],
        }


    def tool_executor_node(self, state: ReActAgentState) -> Command[Literal["reflection", END]]:  # type: ignore
        """Execute tool calls from the last action tool call"""
        tool_call = state.tool_calls_history[-1]
        tool_call_name = tool_call.name
        tool_call_args = tool_call.arguments        
        
        proposed_final_answer: Optional[Any] = None

        # Provide code_execute tool backed by interpreter
        def code_execute(code: str) -> str:
            _, logs, _ = self.code_interpreter.sync_execute_code(code)            
            return logs

        # Route filtered tools; include code_execute only for CODE route
        route = RouteEnum(state.router_history[-1].route)
        route_config = self.routes_config.get(route)
        if not route_config:
            raise ValueError(f"No route configuration found for route {route}")
        
        runtime_registry: Dict[str, Any] = route_config.tool_map.copy()
        
        if route == RouteEnum.CODE:
            runtime_registry["code_execute"] = code_execute

        # final answer - directly accept and end (review disabled)
        if tool_call_name == 'final_answer':
            final_answer = tool_call_args['answer']
            return Command(
                goto=END,
                update={
                    "final_answer": final_answer,
                }
            )
        
        # DISABLED: Review final answer node
        # if tool_call_name == 'final_answer':
        #     proposed_final_answer = tool_call_args['answer']
        #     return Command(
        #         goto="review_final_answer", 
        #         update={
        #             "proposed_final_answer": proposed_final_answer,
        #         }
        #     )

        # Intercept describe tool calls and handle them with agent context
        if tool_call_name in ['describe_image', 'describe_audio', 'describe_pdf']:
            tool_call_name = cast(Literal["describe_image", "describe_audio", "describe_pdf"], tool_call_name)
            try:
                url_or_path = tool_call_args.get('url_or_path', '')
                if not url_or_path:
                    raise ValueError("Error: url_or_path argument is required for describe tools")
                
                observation = handle_describe_call(
                    node_id=self.node_id,
                    tool_call_name=tool_call_name,
                    url_or_path=url_or_path,
                    state=state,
                    query=self.query,
                    context=self.context,
                    browser_use_adapter=self.browser_use_adapter,
                    describe_image_module=self.describe_image_module,
                    describe_audio_module=self.describe_audio_module,
                    describe_pdf_module=self.describe_pdf_module,
                )
            except Exception as e:
                observation = f"Error in {tool_call_name}: {e}\n{traceback.format_exc()}"
                logger.exception(f"tool_executor_node: Error in {tool_call_name}: {e}")
       
        else:
            # other tools get executed here and we put result into observations_history
            max_len = 800_000
            try:
                tool = runtime_registry[tool_call_name]
                result = tool(**tool_call_args)
                # Pass strings through as-is so they don't get double quoted
                if isinstance(result, str):
                    # truncate
                    observation = truncate_str(result, max_len)
                else:
                    try:
                        # recursively truncate field values before serialization
                        # this function recursively converts any pydantic models to dicts
                        truncated_result = recursively_truncate_strings(result, max_len)
                        observation = json.dumps(truncated_result, default=str)
                    except Exception:
                        observation = str(result)
            except Exception as e:
                observation = f"Error in {tool_call_name}: {e}\n{traceback.format_exc()}"
                logger.exception(f"tool_executor_node: Error in {tool_call_name}: {e}")
        
        return Command(
            goto="reflection", 
            update={
                "observations_history": [observation],
            }
        )

    # DISABLED: Review final answer method - kept for easy re-enabling
    # def review_final_answer(self, state: ReActAgentState) -> Command[Literal["reflection",
    #                                                                         "domain_router",
    #                                                                         END, #type: ignore
    #                                                                         ]]:
    #     """
    #     Review the final answer and approve or reject.
    #     Review result goes to observations_history. 
    #     If final answer accepted, we end the graph.
    #     If not, we go back to reflection.
    #     """
    #
    #     proposed_final_answer = state.proposed_final_answer
    #
    #     # remember these can be falsey
    #     if proposed_final_answer is None:
    #         logger.error(f"{self.node_id}: review_final_answer: No proposed final answer found. Going back to domain router.")
    #         return Command(goto="domain_router")
    #
    #     # Use helper function to build complete history
    #     history = build_complete_history_items(state)
    #
    #     logger.info(f"{self.node_id}: review_final_answer: Sending {len(history)} messages to review model.")
    #     inputs = dict(
    #         proposed_final_answer=proposed_final_answer,
    #         query=self.query,
    #         context=self.context,
    #         history=history,
    #     )
    #     final_answer_review_prediction = self.review_final_answer_module(**inputs)
    #     final_answer_review_step = FinalAnswerReviewStepSignature.from_inputs_and_prediction(inputs=inputs, prediction=final_answer_review_prediction)
    #     final_answer_review_result = FinalAnswerReviewResult(
    #         approved=final_answer_review_step.approved, 
    #         explanation=final_answer_review_step.explanation,
    #         )
    #
    #     logger.info(f"{self.node_id}: review_final_answer: result: {final_answer_review_result.model_dump_json(indent=2)}")
    #
    #     # REJECTED ANSWER -  go back to llm
    #     if final_answer_review_result.approved is False:
    #         destination = "reflection"
    #         final_answer = None
    #     else:
    #         # APPROVED ANSWER - set final answer
    #         destination = END
    #         final_answer = proposed_final_answer
    #
    #     # This appends the final answer review result to observations. The length of observations can now be greater than the length of reflections and actions.
    #     # if needed, can change to mutate observations_history
    #
    #     return Command(goto=destination, 
    #                    update={
    #                        "proposed_final_answer": None,
    #                        "final_answer": final_answer,
    #                        "final_answer_reviews_history": [final_answer_review_step],
    #                        "observations_history": [final_answer_review_result.model_dump_json()],
    #                    })


    def close(self) -> None:
        """Explicitly close per-agent resources (browser, browser_use, etc.)."""
        # Close browser_use adapter if it exists
        if self.browser_use_adapter is not None:
            try:
                self.browser_use_adapter.close()
                logger.info(f"{self.node_id}: Closed browser_use adapter")
            except Exception as e:
                logger.warning(f"{self.node_id}: Error closing browser_use adapter: {e}", exc_info=True)
        
        # Close code interpreter if it exists
        if self.code_interpreter is not None:
            try:
                logger.info(f"{self.node_id}: Closing code interpreter")
                self.code_interpreter.close()
                logger.info(f"{self.node_id}: Closed code interpreter")
            except Exception as e:
                logger.warning(f"{self.node_id}: Error closing code interpreter: {e}", exc_info=True)
        
        logger.info(f"{self.node_id}: Closed all resources")


    def build_graph(self, disable_checkpointer: bool = False) -> CompiledStateGraph:
        """Build and return the compiled LangGraph workflow."""
        # Create the workflow
        workflow = StateGraph(ReActAgentState)

        retry_policy = RetryPolicy(retry_on=retry_on)

        # Add nodes
        workflow.add_node("reflection", self.reflection_node, retry=retry_policy)
        workflow.add_node("domain_router", self.domain_router_node, retry=retry_policy)
        workflow.add_node("action", self.action_node, retry=retry_policy)  # Consolidated action node
        workflow.add_node("tool_executor", self.tool_executor_node)
        # DISABLED: Review final answer node
        # workflow.add_node("review_final_answer", self.review_final_answer, retry=retry_policy)

        # Set the entry point and flow
        workflow.set_entry_point("reflection")
        workflow.add_edge("reflection", "domain_router")
        workflow.add_edge("domain_router", "action")  # Router -> consolidated action
        workflow.add_edge("action", "tool_executor")  # Action -> tool executor
        # tool_executor routes to either "reflection" or END (when final_answer called) via Command
        # DISABLED: review_final_answer node - final_answer now goes directly to END
        # Previously: tool_executor -> "review_final_answer" -> END or "reflection"

        compile_kwargs = dict()
        if disable_checkpointer:
            compile_kwargs["checkpointer"] = False

        compiled_react_agent_graph = workflow.compile(**compile_kwargs)

        return compiled_react_agent_graph


def build_react_agent_node(
        query: str,
        context: str,
        reflection_module: dspy.Module,
        routes_config: Dict[RouteEnum, ReactAgentModuleRouteConfig],
        domain_router_module: dspy.Module,
        review_final_answer_module: dspy.Module,  # Kept for compatibility, but not used
        browser_use_adapter: BrowserUseAdapter,
        locals: Optional[Dict[str, Any]] = None,
        disable_checkpointer: bool = False,
    ):
    """Compatibility wrapper for ReActAgent class.

    Flow: reflection -> router -> action (consolidated) -> tool executor (observation) -> reflection.
    Code execution is only through the `code` tool.
    """
    from exo.dspy_modules.describe import DescribeImageModule, DescribeAudioModule, DescribePDFModule
    agent = ReActAgent(
        query=query,
        context=context,
        reflection_module=reflection_module,
        routes_config=routes_config,
        domain_router_module=domain_router_module,
        # DISABLED: review_final_answer_module=review_final_answer_module,
        describe_image_module=DescribeImageModule(),
        describe_audio_module=DescribeAudioModule(),
        describe_pdf_module=DescribePDFModule(),
        browser_use_adapter=browser_use_adapter,
        locals=locals,
    )
    return agent.build_graph(disable_checkpointer=disable_checkpointer)
