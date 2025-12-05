import dspy
from typing import Optional, Dict
from langchain_core.runnables import RunnableConfig
from exo.models import ReActAgentState
from exo.graphs.react_agent import ReActAgent
from exo.route_config import create_default_route_config
from .domain_router import DomainRouterModule
# from .review_final_answer_module import ReviewFinalAnswerModule
from .format_final_answer_module import FormatFinalAnswerModule
from .reflection_module import ReflectionModule
from exo.route_config import RouteEnum, ReactAgentModuleRouteConfig
from exo.dspy_modules.describe import DescribeImageModule, DescribeAudioModule, DescribePDFModule
from exo.tools.web.browser_use_adapter import BrowserUseAdapter
from exo.utils.dspy_utils import suppress_browser_manager_deepcopy_warnings
import mlflow
from math import floor
import logging

logger = logging.getLogger(__name__)

# Suppress harmless warning about shared_browser_manager deep copy during optimization
suppress_browser_manager_deepcopy_warnings()


class TaskAgentSignature(dspy.Signature):
    task_id: str = dspy.InputField(description="The task id")
    question: str = dspy.InputField(description="The question to answer")
    context: str = dspy.InputField(description="The context to use to answer the question")
    level: int = dspy.InputField(description="The level of the question")
    number_of_steps: int = dspy.InputField(description="The number of steps the human author took to answer the question")
    
    error: Optional[str] = dspy.OutputField(description="The error message if the task agent failed")
    answer: Optional[str] = dspy.OutputField(description="The final answer to the question if the agent succeeded")


class TaskAgentModule(dspy.Module):
    """
    DSPy wrapper that encapsulates router, domain reflection modules, domain action modules,
    and the review module. Its aforward compiles/runs the ReAct graph once and returns final AgentAnswer.
    
    invoke with `aforward`
    Args:
        question: str,
        context: str,
        state: Optional[ReActAgentState] = None,
        config: Optional[RunnableConfig] = None,
    """

    routes_config: Dict[RouteEnum, ReactAgentModuleRouteConfig]
    reflection_module: ReflectionModule
    domain_router_module: DomainRouterModule
    # review_final_answer_module: ReviewFinalAnswerModule
    format_final_answer_module: FormatFinalAnswerModule
    describe_image_module: DescribeImageModule
    describe_audio_module: DescribeAudioModule
    describe_pdf_module: DescribePDFModule
    

    def __init__(self,
                 routes_config: Optional[Dict[RouteEnum, ReactAgentModuleRouteConfig]] = None,
                 describe_image_module: Optional[DescribeImageModule] = None,
                 describe_audio_module: Optional[DescribeAudioModule] = None,
                 describe_pdf_module: Optional[DescribePDFModule] = None,
                 ):
        super().__init__()
        
        self.reflection_module = ReflectionModule()
        self.routes_config = routes_config or create_default_route_config()
        self.domain_router_module = DomainRouterModule()
        # self.review_final_answer_module = ReviewFinalAnswerModule()
        self.format_final_answer_module = FormatFinalAnswerModule()
        self.describe_image_module = describe_image_module or DescribeImageModule()
        self.describe_audio_module = describe_audio_module or DescribeAudioModule()
        self.describe_pdf_module = describe_pdf_module or DescribePDFModule()
        
        # Note: browser_use_adapter is created per-invocation in forward() for browser isolation
        # routes_config[RouteEnum.BROWSER_USE] has placeholder tools that get .func swapped at runtime

        # set all routed submodules as attrs for optimization
        for route_config in self.routes_config.values():
            setattr(self, f"{route_config.route.value}_action_module", route_config.action_module)


    @classmethod
    def load_default(cls) -> 'TaskAgentModule':
        module = cls()

        default_program_path = '/app/exo/dspy_modules/compiled/task_agent/2025-11-07_11-08-50.json'
        logger.info(f"LOADING TASK AGENT MODULE FROM {default_program_path}")
        module.load(default_program_path)
        
        return module

    @classmethod
    def load_distilled(cls) -> 'TaskAgentModule':
        module = cls()

        distilled_program_path = '/app/exo/dspy_modules/compiled/task_agent/2025-11-12-distilled-with-feedback.json'
        logger.info(f"LOADING TASK AGENT MODULE FROM {distilled_program_path}")
        module.load(distilled_program_path)
        
        return module


    def forward(self,                 
                        task_id: str,
                        question: str,
                        context: str,
                        level: int,
                        number_of_steps: int,
                        ) -> dspy.Prediction:
        
        state = ReActAgentState()
        config = RunnableConfig()

        # doubled the limits
        # minimum 5 cycles
        # reflection, router, action, execution
        number_of_nodes = 4
        
        recursion_limit = max(5 * number_of_nodes * 2, number_of_steps * 2 * number_of_nodes * 2)
        # increase by 50% for each level over 1
        recursion_limit = floor(recursion_limit * (1.0 + 0.5 * (level - 1)))

        config["recursion_limit"] = recursion_limit

        logger.info(f"TaskAgentModule: starting task_id: {task_id}\nquestion: {question}\ncontext: {context}\nlevel: {level}\nnumber_of_steps: {number_of_steps}\nrecursion_limit: {recursion_limit}")

        try:
            mlflow.update_current_trace(
                tags={
                    "task_id": task_id,
                    "level": str(level),
                    "number_of_steps": str(number_of_steps),
                    "recursion_limit": str(recursion_limit),
                }
            )
        except Exception as e:
            logger.exception(f"Failed to update current trace with task_id {task_id}: {e}")

        # Create fresh browser adapter for this task (isolated browser context)
        browser_use_adapter = BrowserUseAdapter(
            agent_id=f"task_{task_id}",
            cookie_file="/app/exo/tools/web/cookies.json",
            temp_dir=f"/app/data/.cache/browser_use_temp/{task_id[-5:]}",
            headless=True,
        )
        
        agent = None
        
        try:
            # Create agent - it will handle swapping placeholder browser tools with real ones internally
            agent = ReActAgent(
                query=question,
                context=context,
                reflection_module=self.reflection_module,
                routes_config=self.routes_config,  # Pass original with placeholder tools
                domain_router_module=self.domain_router_module,
                # DISABLED: review_final_answer_module=self.review_final_answer_module,
                describe_image_module=self.describe_image_module,
                describe_audio_module=self.describe_audio_module,
                describe_pdf_module=self.describe_pdf_module,
                browser_use_adapter=browser_use_adapter,
                node_id=f"task_agent_{task_id}",
            )
            compiled_graph = agent.build_graph()
            result = ReActAgentState(**(compiled_graph.invoke(state, config=config)))
            
            logger.info(f"TaskAgentModule: result.final_answer: {result.final_answer} result.error: {result.error}")

            from exo.utils.dspy_utils import retry_on_adapter_error
            # Retry on AdapterParseError with unique rollout_id to bypass cache
            formatted_answer_prediction = retry_on_adapter_error(
                lambda **kw: self.format_final_answer_module(
                    question=question,
                    raw_answer=result.final_answer,
                    **kw
                ),
                max_retries=3
            )
            logger.info(f"TaskAgentModule: formatted_answer_prediction.formatted_answer: {formatted_answer_prediction.formatted_answer}")
            
            try:
                mlflow.update_current_trace(
                    tags={
                        "task_status": "completed",
                    }
                )
            except Exception as e:
                logger.exception(f"Failed to update current trace ({task_id}) with task_status 'completed': {e}")
            
            return dspy.Prediction(
                answer=formatted_answer_prediction.formatted_answer, 
                error=None,
            )
        except Exception as e:
            logger.exception(f"TaskAgentModule: Error in task agent: {e}")
            
            try:
                mlflow.update_current_trace(
                    tags={
                        "task_status": "failed",
                    }
                )
            except Exception as update_exception:
                logger.exception(f"Failed to update current trace ({task_id}) with task_status 'failed': {update_exception}")
            
            return dspy.Prediction(
                answer=None, 
                error=str(e),
            )
        finally:
            if agent is not None:
                try:
                    agent.close()
                    logger.info(f"TaskAgentModule: Closed agent")
                except Exception as cleanup_error:
                    logger.error(f"TaskAgentModule: Error during cleanup: {cleanup_error}", exc_info=True)
                    # Don't re-raise - we want to return the result even if cleanup fails