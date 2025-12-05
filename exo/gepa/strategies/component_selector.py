from typing import Any
from collections import defaultdict
import dspy
from exo.gepa.adapters.dspy_fulltrace_instruction_adapter.dspy_fulltrace_instruction_adapter import DspyFullTraceInstructionAdapter
from gepa.core.adapter import Trajectory
from gepa.core.state import GEPAState
from gepa.proposer.reflective_mutation.base import ReflectionComponentSelector
from exo.gepa.utils.traces import condense_trace, CondensedTraceOutputItem
from dspy.teleprompt.bootstrap_trace import TraceData
from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback
from exo.utils.str_utils import truncate_str
from typing import cast, Optional
import json
import logging
from exo.gepa.models import TaskTrace, FullTraceReflectionOutput, TaskInputs, TaskOutputs

logger = logging.getLogger(__name__)

# probably want to inject human steps or successful traces
class FullTraceReflectionSignature(dspy.Signature):
    """You are the optimization analyzer for a multi-module agent that attempts to solve a task. Your job is to reflect on a full trace of the agent's execution, identify key failures and areas for improvement, identify which module should be modified to have the greatest positive impact, and provide feedback for that module that can be used to improve its instructions.
    
    You will be given a trace for a task that the agent has attempted to solve. 
    The task trace includes:
    - inputs: the question and context given to the agent to solve.
    - outputs: the answer or error from the agent's execution.
    - feedback: simple feedback from the metric with the score and correct answer.
    - human_steps: a string representation of a human's steps that were taken to solve the problem. Human steps can provide guidance as to how the task can be solved successfully, although are not always directly applicable to the agent's capabilities, and can sometimes be outdated.
    - trace: a list of objects, each representing a step in the agent's execution. Each object includes the predictor name which you will use to refer to the component that should be targeted for improvement. Note: For reflection module traces, the facts, constraints, assumptions, and open_questions fields use a deduplication format where repeated items are replaced with references. Items appear as either {"id": "facts_1", "content": "..."} for new content or {"ref": "facts_1"} for references to previously seen content.
    
    Components overview:
    - Reflection: Responsible for processing observations and updating the agent's state representation. Extracts facts, identifies constraints, notes open questions, tracks assumptions, and updates procedural memory based on execution outcomes. NOT responsible for planning.
    - Domain Router: Responsible for high-level strategic planning through route selection. Decides which domain/toolset is most appropriate given the current context, when to switch domains, and overall strategic direction. Action planning implicitly begins here at a strategic level.
    - Action: Domain-specific specialist modules responsible for tactical planning and execution within their domain. Each module has specialized knowledge (e.g., Browser Use Action knows effective web searching/browsing strategies, Code Action knows how to solve problems with Python execution). They plan specific actions and construct tool calls within their domain.
    - Final Answer Reviewer: Responsible for reviewing the final answer to the task.
    - Final Answer Formatter: Responsible for formatting the final answer to the task.
    - Describe Modules: Responsible for providing descriptions of images, audio, and pdf files. Invoked via tool calls.
    
    Program Flow:
    Reflection -> Domain Router -> Action -> Tool Execution -> Observation -> (Back to Reflection until final_answer tool called) -> Final Answer Reviewer -> Final Answer Formatter

    Common Errors:
    - Recursion Limit: The agent exceeded the maximum number of steps. IMPORTANT: Domain Router does NOT control program termination, loop continuation, or routing between major stages (e.g., Reflection→Domain Router→Action or Final Answer Reviewer→Final Answer Formatter). These are automatic and fixed. Domain Router ONLY selects which action module to use (Browser Use, Code, Wikipedia, etc.). Recursion limits mean the agent wasted steps through inefficiency - identify which module's decisions caused repeated failures or unnecessary cycles.

    You should examine the trajectory of the agent, starting at the beginning, and compare it to the humans steps. Often, there is a point at which the agent starts to diverge from a path of likely success. You should identify this point and the component that was most responsible for the divergence. You should then provide feedback for that component that can be used to improve its instructions.

    You need to consider the role of each component in your diagnosis. For example:
    - If the agent failed to properly extract and track information from an observation (missing key facts, failing to note errors or successes, not identifying constraints), this is likely a failure in the Reflection module.
    - If the agent selected an inappropriate domain/toolset, failed to switch domains when needed, or had poor high-level strategic direction, this is likely a failure in the Domain Router module.
    - If the agent selected the right domain but executed poorly within it (ineffective searches, poorly constructed code, bad use of domain-specific tools), this is likely a failure in the relevant Action module (Browser Use, Code, Wikipedia, etc.).
    - If the agent made a mistake that can't be fixed in another component, but should have been caught before finalizing the task, this is likely a failure in the Final Answer Reviewer module.
    - If the agent found what was effectively the correct answer, but the answer is marked incorrect because of a formatting issue, this is likely a failure in the Final Answer Formatter module.

    Your feedback should be specific to the component and its role. For example:
    - Do not provide feedback to Reflection about what actions to take, which domains to use, or how to solve the task. Reflection feedback should focus on information extraction and state tracking (facts, constraints, observations).
    - Domain Router feedback should focus on route/domain selection decisions and when to switch domains, not on how to execute within a domain (that goes to the specific Action module).
    - Action module feedback should focus on execution within that domain: how to construct effective tool calls, domain-specific strategies, and tactical approaches.

    Feedback should be generalizable procedural knowledge, not specific facts or details. For example: Advice on how to conduct a more effective web search, NOT specific details extracted from a particular web search. The feedback given MUST be applicable to other similar tasks, not only to the task shown. Obviously, the feedback should also address the issue you identified from the trace, and help fix it.
    
    ## Feedback Specificity Guidelines:
    
    Use the task details to diagnose the problem, but express feedback in terms of general strategies and patterns. It's OK to reference task specifics when explaining the diagnosis, but the actionable feedback itself should be stated in generalizable terms.
    
    **Acceptable feedback patterns**:
    - ✅ "The agent failed to check the site's internal navigation structure (e.g., artist index pages, category trees) before falling back to search"
    - ✅ "The agent used overly narrow search patterns and didn't vary the query when getting no results (dropping quotes, trying different term combinations)"
    - ✅ "The agent concluded absence of information after limited checks instead of systematically exhausting verification strategies appropriate to the source type"
    - ✅ "The agent didn't explore adjacent time periods when searching for temporal data, which can be necessary when release/publication dates don't align with review/archive dates"
    
    **Too specific - avoid these patterns**:
    - ❌ "The agent failed to check robertchristgau.com's Consumer Guide '90s index or artist pages"
    - ❌ "The agent should have tried site:robertchristgau.com 'This Fire' Paula Cole and then varied to site:robertchristgau.com 'Paula Cole'"
    - ❌ "The agent only checked one 1994 and one 1996 Consumer Guide page for the album"
    - ❌ "The agent should have looked for Christgau's letter-grade reviews (A+ through F scale) rather than accepting emoticon symbols"
    
    **Structure your feedback**:
    1. Briefly state what went wrong using task details for context
    2. Identify the underlying pattern/strategy failure
    3. Provide actionable guidance expressed in general terms that apply to similar situations
    
    If the task fails with an error, you should prioritize guidance that helps fix the error.

    You should also give an estimated impact score for the feedback. This will be used to prioritize the feedback for program updates. 0.0 is no impact, 1.0 is completely transformative impact.
    """

    task_trace: TaskTrace = dspy.InputField(description="Trace for a task that the agent has attempted to solve.")
    
    predictor_name: str = dspy.OutputField(description="The name of the predictor that should be modified to have the greatest positive impact.")
    feedback: str = dspy.OutputField(description="Feedback for the predictor that can be used to improve its instructions.")
    estimated_impact: float = dspy.OutputField(description="The estimated impact of the feedback on the predictor's performance. 0.0 is no impact, 1.0 is completely transformative impact.")


class FullTraceComponentSelector(ReflectionComponentSelector):
    def __init__(self, lm: dspy.LM, adapter: DspyFullTraceInstructionAdapter, rng: Any | None = None):
        self.lm = lm
        self.adapter = adapter
        self.rng = rng

    def __call__(
        self,
        state: GEPAState,
        trajectories: list[Trajectory],
        subsample_scores: list[float],
        candidate_idx: int,
        candidate: dict[str, str],
    ) -> list[str]:

        # (Pdb) trajectories[0].keys()
        # dict_keys(['example', 'prediction', 'trace', 'example_ind', 'score'])
        
        # trajectories score actually has the feedback I injected
        #   trajectories[0]['score']['feedback']
        
        # create map from dspy's string representation of string to named predictors
        signature_to_name = {}
        for name, pred in self.adapter.student.named_predictors():
            # stage is unique identifier generated on init. should remain stable across deepcopy() when gepa does build_program()
            sig_key = pred.stage
            signature_to_name[sig_key] = name

        full_trace_reflector = dspy.ChainOfThought(
            signature=FullTraceReflectionSignature,
            )
        full_trace_reflector.set_lm(self.lm)

        all_reflection_outputs: list[FullTraceReflectionOutput] = []

        for data in trajectories:
            data = cast(TraceData, data)
            if not isinstance(data, dict):
                logger.warning(f"Trace data is not a dict: {data}")
                continue
            if "trace" not in data or "example" not in data or "prediction" not in data:
                logger.warning(f"Trace data missing required fields (trace, example, prediction): {data}")
                continue

            score_with_feedback = cast(ScoreWithFeedback, data["score"])
            feedback = score_with_feedback.feedback
            if score_with_feedback.score == 1.0:
                logger.info("Skipping trajectory with perfect score")
                continue

            # Add predictor names to trace data
            trace_with_names = []
            for predictor_obj, inputs, prediction in data["trace"]:
                sig_key = predictor_obj.stage
                predictor_name = signature_to_name.get(sig_key)
                
                # Skip trace items where predictor is not found in the mapping
                if predictor_name is None:
                    logger.warning(
                        f"Predictor with stage '{sig_key}' not found in signature_to_name mapping. "
                        f"Skipping this trace item. predictor_obj: {predictor_obj}"
                    )
                    continue

                trace_with_names.append({
                    "predictor_name": predictor_name,
                    "inputs": inputs,
                    "prediction": prediction
                })

            condensed_trace = condense_trace(trace_with_names)
            human_steps = data['example']['human_steps']
            
            tasks_inputs = TaskInputs(
                question=data['example']['question'],
                context=data['example']['context'],
            )
            tasks_outputs = TaskOutputs(
                answer=data['prediction']['answer'],
                error=data['prediction']['error'],
            )
            task = TaskTrace(
                inputs=tasks_inputs,
                outputs=tasks_outputs,
                human_steps=human_steps,
                trace=condensed_trace,
                feedback=feedback,
            )
            
            # should include score with feedback
            out = full_trace_reflector(
                task_trace=task,
            )

            out = FullTraceReflectionOutput(**out.toDict())
            logger.info(f"FullTraceReflectionOutput: {json.dumps(out.model_dump(), indent=2)}")

            all_reflection_outputs.append(out)
            
        # make component -> feedback list map
        all_names_and_feedback: dict[str, list[FullTraceReflectionOutput]] = {}
        for out in all_reflection_outputs:
            if out.predictor_name not in all_names_and_feedback:
                all_names_and_feedback[out.predictor_name] = []
            all_names_and_feedback[out.predictor_name].append(out)

        # Store assessments in adapter for later use in make_reflective_dataset.
        # This is a workaround to pass iteration-scoped data without modifying GEPAState.
        self.adapter.set_component_assessments_for_iteration(state.i, all_names_and_feedback)

        # accumulate estimated impact scores
        totals: defaultdict[str, float] = defaultdict(float)
        for output in all_reflection_outputs:
            totals[output.predictor_name] += output.estimated_impact

        highest_impact_predictor = max(totals, key=lambda x: totals[x])

        return [highest_impact_predictor]


