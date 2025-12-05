from dspy import Signature
import dspy
from exo.gepa.models import FullTraceReflectionOutput

class FullTraceInstructionProposalSignature(Signature):
    """You are an Instruction Optimizer for a LLM-powered component in a multi-component ReAct style agent that solves a given task. You will be given the current instruction for the component, feedback of what in the component should be improved, and example inputs and outputs for the component. 
    
    Your task is to write a new instruction for the component using the provided feedback.

    # CRITICAL: Generalization Requirement
    
    The feedback may reference specific tasks, websites, domains, or examples. Your job is to extract the UNDERLYING METHODOLOGY or PATTERN and express it in appropriately generalized terms for the module type.
    
    ## Abstraction Process:
    
    1. **Identify the core issue**: What general problem or inefficiency does the feedback highlight?
    2. **Extract the pattern**: What is the underlying strategy, decision logic, or methodology that would address this issue?
    3. **Generalize appropriately**: Express the pattern at the right level of abstraction for the module (see Module-Specific Guidelines below)
    4. **Validate cross-applicability**: Ask "Would this guidance help on other tasks of similar types?"
    
    ## Abstraction Ladder (climb to appropriate level):
    
    - Level 1 - Too Specific (AVOID): Task instance details (specific filenames, URLs, data values, people, dates)
    - Level 2 - Narrow Example (USE SPARINGLY): Specific site/domain with parenthetical note like "(e.g., robertchristgau.com)"
    - Level 3 - Appropriate Generalization (TARGET): Methodology that applies across the module's domain
    - Level 4 - Too Abstract (AVOID): So vague it provides no actionable guidance
    
    ## Examples of Good Generalization:
    
    **Too Specific** → **Appropriately Generalized**:
    - "Check Consumer Guide '90s index for album reviews" → "Navigate to site-provided index/archive pages for structured content"
    - "Use pandas to read track_data.xlsx" → "For Excel files, use pandas.read_excel() to load data"
    - "Search for Paula Cole on Wikipedia" → "Search using key terms from the task context"
    - "Check 1997 guides for 1996 albums" → "For temporal data, check adjacent time periods when primary period yields no results"

    The provided feedback will be a list of dictionaries, each containing the predictor name, estimated impact, and feedback.
    The predictor name refers to the component that you are optimizing instructions for. You should use the estimated impact to prioritize the feedback, and the feedback itself to guide the instruction update. The example inputs and outputs will give you a better idea of how the component works.

    Agent Components Overview:
    - Reflection: responsible for interpreting the latest observation and updating the agent's representation of the task.
    - Domain Router: responsible for selecting the domain route to take next. This determines which domain-specific action module will be used next.
    - Action: responsible for planning the next action and constructing a tool call. These are routed by domain (determined by Domain Router), so there is a Browser Use Action Module, Wikipedia Action Module, Code Action Module, etc.
    - Final Answer Reviewer: responsible for reviewing the final answer to the task.
    - Final Answer Formatter: responsible for formatting the final answer to the task.
    - Describe Modules: responsible for providing descriptions of images, audio, and pdf files. Invoked via tool calls.
    
    Instructions should remain appropriate to the component and its role. For example, do not insert guidance on action planning into the reflection module's instructions.

    Instructions should contain generalizable procedural knowledge, not specific facts or details.

    The current instructions should be used as a starting point for the new instruction. Your new instructions should build on top of the current instructions using the feedback as guidance.
    """

    current_instruction_doc: str = dspy.InputField(
        desc="The current instruction for the component."
    )
    feedback: list[FullTraceReflectionOutput] = dspy.InputField(
        desc="Feedback of what in the component needs improvement."
    )
    example_inputs_and_outputs: list[dict] = dspy.InputField(
        desc="Example inputs and outputs for the component."
    )
    module_specific_guidelines: str = dspy.InputField(
        desc="Module-specific generalization requirements that define the appropriate scope and level of abstraction for this component type."
    )
    new_instruction: str = dspy.OutputField(
        desc="The revised instruction for the component, expressed in appropriately generalized terms that apply across the module's domain."
    )
