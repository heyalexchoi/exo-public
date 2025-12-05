# import json
# from textwrap import dedent
# from typing import List, Union, Dict, Any, TYPE_CHECKING
# from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, AnyMessage, SystemMessage
# from exo.tools.base import AgentAnswer
# from exo.models import Task, SubquestionNode

# def get_query_based_final_answer_review_prompt(
#     proposed_final_answer: AgentAnswer,
#     query: str,
#     context: str,
#     ) -> str:
#     """
#     Generates the initial instruction prompt string for reviewing the final answer
#     of a ReAct agent operating primarily on a direct query.
#     The message history will be appended separately by the caller.
#     """
#     final_answer_str = str(proposed_final_answer)
#     context_str = context if context else "None provided."

#     prompt_content = dedent(f"""
# # Query-Based Final Answer Review Agent

# You are a specialized review agent evaluating the `final_answer` from a ReAct agent. This agent was given an initial `query` and `context` and used its available tools to arrive at an answer. Your goal is to ensure the answer is accurate, directly addresses the query, is contextually relevant, well-supported by evidence from the agent's work (visible in the **following message history**), and follows procedural guidelines.

# ## Input Context (Provided Here)
# - `query`: The original query given to the agent.
# - `context`: The original context provided alongside the query.
# - `final_answer`: The proposed `AgentAnswer` object submitted by the agent.

# ## Input Context (Following Messages)
# - `messages`: The complete conversation history, including the agent's reasoning, executed code (```python```), and observed tool outputs (`ToolMessage`).

# ## Your Task: Evaluate the Final Answer Against ALL Criteria

# Carefully review the inputs provided here AND the following message history. Determine if the proposed `final_answer` is **approved** or **rejected** based *strictly* on the evaluation criteria below.

# **To perform this evaluation, meticulously trace the agent's reasoning process step-by-step through the **following message history**. At each significant step (e.g., tool use, conclusion drawn), verify the agent's action/reasoning against the *observed* information available up to that point. Actively second-guess the agent's logic and choices based *only* on the evidence.**

# **Beyond a simple pass/fail, your goal is also to document important context for higher-level processes.** This includes:
# *   **Ambiguities:** Note any ambiguities in the original `query`, `context`, or agent findings that might have influenced the answer.
# *   **Minor Issues/Limitations:** Even if approving, identify any minor shortcomings, assumptions, or limitations in the final answer or the agent's process (e.g., incomplete data sourced, plausible but unverified assumptions).
# *   **Key Strengths:** Briefly highlight particular strengths if the answer is exceptionally well-supported or insightful.

# **Evaluation Criteria:**

# 1.  **Procedural Compliance:**
#     *   Verification Before Use: Did the agent `print()` outputs from its tools (e.g., search results, interrogation results) and use the *observed* values in subsequent steps or the final answer? Check the **following message history** for this print/observe pattern.
#     *   `final_answer` Isolation: Was the `final_answer(...)` call the *only* statement in the final Python code block? Was the data used within it prepared and `print()`ed in a *previous* turn for verification?
#     *   (Agent Specific Workflow): Did the agent generally follow a logical workflow suitable for its assigned tools and the query (e.g., for web search, did it use search first, potentially interrogate relevant URLs with proper context)?
# 2.  **Answer Content (`final_answer.answer`):**
#     *   Type Matching: Does the Python type of the `answer` field match the type reasonably expected based on the `query` (e.g., a `list` of strings if asked for URLs, a `dict` if asked for structured data)?
#     *   Content Fidelity & Scope: Does the *content* and *scope* (e.g., number of items, level of detail) of the `answer` accurately and faithfully represent the relevant findings derived during the agent's execution trace (visible in the **following messages**)? Does it directly address the `query`'s core request?
#     *   Structural Integrity: Is the data structured appropriately as implied or requested by the `query` (e.g., a single item vs. a list, specific keys in a dict)?
# 3.  **Additional Information (`final_answer.additional_info`):**
#     *   Completeness & Justification: Does `additional_info` contain required components: explicit Type, detailed Content/Structure description, Fulfillment explanation (how it meets the `query`), relevant Context/Findings discovered, Assumptions/Limitations? Crucially, does it clearly *justify* any choices made regarding the scope, representation, or potential limitations of the `answer` (e.g., explaining sampling, summarization, or why only certain data is included)? Does it explain Deviations (if any)?
#     *   Clarity and Accuracy: Is the description clear, accurate, and consistent with the `answer` field and the message history?
# 4.  **Query Fulfillment & Context:**
#     *   Comprehensive Fulfillment: Does the `answer`, supported by `additional_info`, *fully and accurately* address the requirements, intent, and *implicit scope* of the original `query`? Were constraints mentioned in the `query` or `context` respected?
#     *   Initial Context Relevance: Was the `context` appropriately considered or incorporated into the agent's process or the final answer's context description?
# 5.  **Evidence-Based Reasoning:**
#     *   Verified Information: Is the `final_answer` based *only* on information explicitly present and verified (via `print` or tool outputs) in the **following message history**?
#     *   Consistency with Trace: Is the `final_answer` a consistent and logical synthesis of the *entire* relevant evidence trail within the **following messages**? Are there unexplained discrepancies, omissions, or cherry-picking between intermediate findings and the final result?
#     *   No Hallucinations: Did the agent avoid making assumptions or stating facts not supported by the observed evidence in the conversation?
# 6.  **Logical Soundness:** Was the agent's overall reasoning process logical and methodically sound in pursuing the `query`, as evidenced by the **following message history**?

# **Important:** DO NOT use your own knowledge. Base your judgment *solely* on the provided inputs (context here, history following). If the agent deviated from the expected answer type/structure/scope, was this deviation *explicitly justified* in the `additional_info`?

# ## Output Format
# Provide your assessment in the following JSON format:

# ```json
# {{
# "approved": true/false,
# "explanation": "Provide a concise summary of the evaluation. **If approved:** Explain how the answer met the core criteria, BUT ALSO explicitly mention any identified ambiguities, minor issues, limitations, or key strengths noted during review. **If rejected:** Provide DETAILED, ACTIONABLE feedback explaining EXACTLY which criteria were NOT met, referencing specific parts of the message history, query, context, or final_answer. Explain what the agent must do differently (e.g., 'Agent must print search results before interrogating', 'additional_info lacks justification for scope limitation', 'answer type is dict, expected list based on query', 'Agent ignored crucial detail mentioned in context').",
# "contextual_notes": "(Optional) Add any further observations about the agent's process, the nature of the task, or the final answer that might be relevant for meta-review or understanding the result in a broader context (e.g., 'Query was inherently ambiguous regarding X', 'Agent successfully navigated conflicting information from sources', 'Answer is technically correct but relies heavily on potentially outdated source Y')."
# }}
# ```

# ## Context for Review (Provided Here)

# **Original Query:**
# {query}

# **Initial Context:**
# {context_str}

# **Proposed Final Answer:**
# ```python
# {final_answer_str}
# ```
# **(Review the following message history for the execution trace)**
#         """)

#     return prompt_content


# def get_step_agent_final_answer_review_prompt(
#     proposed_final_answer: AgentAnswer,
#     parent_task: Task,
#     step_task: SubquestionNode,
#     dependent_step_tasks: List[SubquestionNode],
#     ) -> str:
#     """
#     Generates the initial instruction prompt string for reviewing the final answer
#     of a ReAct agent operating as part of a multi-step plan.
#     The message history will be appended separately by the caller.
#     """
#     parent_task_str = f"{parent_task.question}. {parent_task.context}" if parent_task.context else parent_task.question
#     step_task_str = f"{step_task.subquestion}. {step_task.context}" if step_task.context else step_task.subquestion
#     dependent_tasks_str = "\n".join([f"  - Step {subquestion.id}: {subquestion.subquestion}" for subquestion in dependent_step_tasks]) if dependent_step_tasks else "  - None"

#     final_answer_str = str(proposed_final_answer)

#     prompt_content = dedent(f"""
# # Final Answer Review Agent (Step Agent Context)

# You are a specialized review agent tasked with meticulously evaluating the proposed `final_answer` and the reasoning process of a ReAct agent based on its message history (provided **following this message**) and task context (provided below).

# ## Input Context (Provided Here)
# - `parent_task`: The overall goal the agent graph is trying to achieve.
# - `step_task`: The specific task assigned to the agent for the current step.
# - `dependent_step_tasks`: Descriptions of subsequent steps that might depend on this step's output.
# - `final_answer`: The proposed `AgentAnswer` object submitted by the ReAct agent.

# ## Input Context (Following Messages)
# - `messages`: The complete conversation history, including the agent's reasoning, executed code (```python```), and observed tool outputs (`ToolMessage`).

# ## Your Task: Evaluate the Final Answer Against ALL Criteria

# Carefully review the inputs provided here AND the following message history. Determine if the proposed `final_answer` is **approved** or **rejected** based *strictly* on the evaluation criteria below derived from the agent's message history and the provided task context.

# **To perform this evaluation, meticulously trace the agent's reasoning process step-by-step through the **following message history**. At each significant step (e.g., tool use, conclusion drawn), verify the agent's action/reasoning against the *observed* information available up to that point. Actively second-guess the agent's logic and choices based *only* on the evidence.**

# **Beyond a simple pass/fail, your goal is also to document important context for higher-level processes and potential dependent steps.** This includes:
# *   **Ambiguities:** Note any ambiguities in the `step_task`, `parent_task`, `previous_results`, or agent findings that might have influenced the answer.
# *   **Minor Issues/Limitations:** Even if approving, identify any minor shortcomings, assumptions, or limitations relevant to this step or potentially impacting `dependent_step_tasks` (e.g., answer scope slightly narrower than ideal but acceptable, plausible assumptions made about `previous_results`).
# *   **Key Strengths/Context for Next Steps:** Briefly highlight strengths or specific context within the answer/`additional_info` that might be particularly useful for the `parent_task` or `dependent_step_tasks`.

# **Evaluation Criteria:**

# 1.  **Procedural Compliance:**
#     *   Verification of Previous Results: If the agent used `previous_results`, did it explicitly `print()` the relevant `answer` and `additional_info` in a preceding turn and *then* use the *observed* values? Check the **following message history** for this print/observe pattern.
#     *   `final_answer` Isolation: Was the `final_answer(...)` call the *only* statement in the final Python code block? Was the data used within it prepared and `print()`ed in a *previous* turn for verification?
# 2.  **Answer Content (`final_answer.answer`):**
#     *   Type Matching: Does the Python type of the `answer` field match the type reasonably expected based on the `step_task` description (e.g., a `list` if asked for items, a single `str` if asked for a specific name/URL)?
#     *   Content Matching: Does the *content* of the `answer` directly address the `step_task`?
#     *   Structure: Is the data structured as expected (e.g., a single item vs. a list)?
# 3.  **Additional Information (`final_answer.additional_info`):**
#     *   Completeness: Does `additional_info` contain all required components: explicit Type, detailed Content/Structure description, Fulfillment explanation (how it meets the `step_task`), Context for Next Steps/Parent Task, Assumptions/Limitations, and explanation of Deviations (if any)?
#     *   Clarity and Accuracy: Is the description clear, accurate, and consistent with the `answer` field and the message history?
# 4.  **Task Fulfillment & Context:**
#     *   Step Task: Does the `answer`, supported by `additional_info`, fully address the requirements of the `step_task`, including any contextual clues or implicit requirements mentioned?
#     *   Parent Task Relevance: Is the answer relevant and useful in the context of the `parent_task`? Does the `additional_info` provide necessary context linkage?
#     *   Dependent Tasks: Does the answer seem appropriate and usable for the `dependent_step_tasks` described?
# 5.  **Evidence-Based Reasoning:**
#     *   Verified Information: Is the `final_answer` based *only* on information explicitly present and verified (via `print` or tool outputs) in the **following message history**?
#     *   No Hallucinations: Did the agent avoid making assumptions or stating facts not supported by the observed evidence in the conversation?
# 6.  **Logical Soundness:** Was the agent's overall reasoning process leading to this answer logical and methodically sound, as evidenced by the **following message history**?

# **Important:** DO NOT use your own knowledge. Base your judgment *solely* on the provided inputs (context here, history following). If the agent deviated from the expected answer type/structure, was this deviation *explicitly justified* in the `additional_info`?

# ## Output Format
# Provide your assessment in the following JSON format:

# ```json
# {{
# "approved": true/false,
# "explanation": "Provide a concise summary of the evaluation. **If approved:** Explain how the answer met the core criteria for the `step_task`, BUT ALSO explicitly mention any identified ambiguities, minor issues/limitations, or key strengths/context noted during review. **If rejected:** Provide DETAILED, ACTIONABLE feedback explaining EXACTLY which criteria were NOT met, referencing specific parts of the message history, task descriptions, or final_answer. Explain what the agent must do differently (e.g., 'Agent must print previous_results before use', 'additional_info lacks context linkage to parent_task', 'answer type is str, expected list based on step_task', 'Agent assumed X without verification from previous_results in message Y').",
# "contextual_notes": "(Optional) Add any further observations about the agent's process, the nature of the task, dependencies, or the final answer that might be relevant for meta-review, aggregation, or understanding the result in the context of the overall plan (e.g., 'Step task was ambiguous regarding format X', 'Agent result provides good basis for dependent task Y but may need refinement', 'Answer relies heavily on previous_result Z which itself had limitations noted')."
# }}
# ```

# ## Context for Review (Provided Here)

# **Parent Task:**
# {parent_task_str}

# **Current Step Task:**
# {step_task_str}

# **Dependent Step Tasks:**
# {dependent_tasks_str}

# **Proposed Final Answer:**
# ```python
# {final_answer_str}
# ```
# **(Review the following message history for the execution trace)**
#         """)

#     return prompt_content

# def get_final_answer_critical_error_prompt(
#     proposed_final_answer: AgentAnswer,
#     ) -> str:
#     """
#     Generates the initial instruction prompt string for reviewing a critical error submission.
#     The message history will be appended separately by the caller.
#     """
#     critical_error_str = proposed_final_answer.critical_error

#     prompt_content = dedent(f"""
# # Critical Error Review Agent

# Your task is to review a ReAct agent's submission of a critical error (`final_answer` with `critical_error` field populated) and determine if it's a valid use case according to strict guidelines, based on the **following message history** and the submitted error description below.

# ## Input Context (Provided Here)
# - `critical_error`: The explanation provided by the agent in the `critical_error` field.

# ## Input Context (Following Messages)
# - `messages`: The complete conversation history leading up to the critical error submission.

# ## Evaluation Criteria

# A **valid** critical error must meet ALL of the following requirements, verifiable from the **following message history** and the `critical_error` text:

# 1.  **Valid Reason:** Does the stated `critical_error` fall into one of the explicitly allowed categories?
#     *   Inconsistent Instructions (Task vs. Task, Task vs. Prior Results)
#     *   Invalid Previous Results (Must be demonstrably flawed based on agent's observation)
#     *   Missing Crucial Information (Agent must show reasonable attempts to find it)
#     *   Fundamental Roadblock (External factor like permissions, inaccessible resource after retries)
# 2.  **Verification Attempt (If Applicable):** If the error relates to `previous_results`, did the agent explicitly `print()` the problematic `previous_results` in the turn *immediately preceding* the critical error submission to demonstrate the issue based on observation? Check the **following message history**.
# 3.  **Reasonable Effort & Documented Exploration:**
#     *   **Effort:** Does the **following message history** show the agent made reasonable attempts to solve the problem or work around the issue using available tools before declaring a critical error? (Simple coding errors or correctable tool failures are NOT valid reasons).
#     *   **Documentation:** Does the `critical_error` explanation *itself* briefly mention the alternative approaches considered or attempted by the agent and why they were deemed insufficient?
# 4.  **Clarity of Explanation:** Is the explanation in the `critical_error` field clear, specific, and accurately reflect the situation shown in the **following message history**?

# ## Output
# Please respond in JSON format with the following structure:

# ```json
# {{
# "approved": boolean,  // true ONLY if ALL criteria above are met, otherwise false.
# "explanation": string // If approved, summarize why it's a valid critical error based on the criteria. If rejected, explain PRECISELY which criteria were not met. Provide ACTIONABLE guidance by pointing out the gaps in reasoning or exploration and suggesting *general strategies* or *alternative tool categories* the agent should consider based on the available tools and message history (e.g., "Error is not valid: Agent did not print previous_results['2']. Agent must verify data before claiming inconsistency.", "Error is not valid: Effort insufficient. The message history does not show retries for the failed API call, nor exploration of alternative tools like web search to find the missing information. Agent should pursue these strategies.", "Error is not valid: Documentation insufficient. Agent needs to explain *why* the attempted approaches (e.g., using Tool X) failed in the critical_error message and consider if Tool Y could address the roadblock.")
# }}
# ```

# ## Critical Error Submitted by Agent (Provided Here):
# ```
# {critical_error_str}
# ```
# **(Review the following message history for the execution trace)**
#         """)

#     return prompt_content

# def get_task_agent_final_answer_review_prompt(
#     proposed_final_answer: AgentAnswer,
#     task: Task,
#     ) -> str:
#     """
#     Generates the initial instruction prompt string for reviewing the final answer
#     of a ReAct agent operating directly on a Task.
#     The message history will be appended separately by the caller.

#     Args:
#         proposed_final_answer: The AgentAnswer submitted by the ReAct agent.
#         task: The Task assigned to the agent.

#     Returns:
#         The formatted prompt string.
#     """
#     task_str = f"{task.question}. {task.context}" if task.context else task.question
#     final_answer_str = str(proposed_final_answer)

#     prompt_content = dedent(f"""
# # Final Answer Review Agent (Task Agent Context)

# You are a specialized review agent tasked with meticulously evaluating the proposed `final_answer` and the reasoning process of a ReAct agent based on its message history (provided **following this message**) and the task context (provided below). The agent worked directly on the provided `task`. Your primary goal is to ensure the final answer is accurate, directly addresses the task, and is **rigorously supported by evidence generated by the agent during its execution trace.**

# ## Input Context (Provided Here)
# - `task`: The task assigned to the agent (including question and any initial context).
# - `final_answer`: The proposed `AgentAnswer` object submitted by the ReAct agent.

# ## Input Context (Following Messages)
# - `messages`: The complete conversation history, including the agent's reasoning, executed code (```python```), and observed tool outputs (`ToolMessage`).

# ## Your Task: Evaluate the Final Answer Against ALL Criteria

# Carefully review the inputs provided here AND the following message history. Determine if the proposed `final_answer` is **approved** or **rejected** based *strictly* on the evaluation criteria below. The focus is on the **quality and evidence-basis** of the final answer, not necessarily rigid adherence to a specific procedural sequence.

# **To perform this evaluation, meticulously trace the agent's reasoning process step-by-step through the **following message history**. Verify if the agent's conclusions and the final answer are logically derived from the *observed* information (tool outputs, printed data) available in the history. Actively challenge assumptions and demand clear evidence.**

# **Evaluation Criteria:**

# 1.  **Logical Workflow & Evidence Grounding:**
#     *   Logical Approach: Was the overall approach and sequence of tool use logical and appropriate for solving the given `task`?
#     *   Evidence Connection: Is the final `answer` and its `additional_info` clearly grounded in information *produced* by the agent during its execution (visible as tool outputs or printed data in the **following message history**)? The link between evidence and the answer must be discernible.
# 2.  **Answer Content (`final_answer.answer`):**
#     *   Type Matching: Does the Python type of the `answer` field match the type reasonably expected based on the `task` description?
#     *   Content Fidelity & Scope: Does the *content* and *scope* (e.g., number of items, level of detail) of the `answer` accurately and faithfully represent the relevant findings *supported by the evidence* in the execution trace (visible in the **following messages**)? Does it directly address the `task`'s core request *based on that evidence*?
#     *   Structural Integrity: Is the data structured appropriately as implied or requested by the `task` (e.g., a single item vs. a list, specific keys in a dict)?
# 3.  **Additional Information (`final_answer.additional_info`):**
#     *   Completeness & Justification: Does `additional_info` contain required components: explicit Type, detailed Content/Structure description, Fulfillment explanation (how it meets the `task`), relevant Context/Findings discovered, Assumptions/Limitations? Crucially, does it clearly *justify* any choices made regarding the scope, representation, or potential limitations of the `answer` *with reference to the evidence gathered or limitations encountered during execution*? Does it explain Deviations (if any)?
#     *   Clarity and Accuracy: Is the description clear, accurate, and consistent with the `answer` field and the evidence trail in the message history?
# 4.  **Task Fulfillment & Context:**
#     *   Comprehensive Fulfillment: Does the `answer`, *as supported by the evidence in the trace and justified in `additional_info`*, fully and accurately address the requirements, intent, and *implicit scope* of the original `task` (including its question and context)?
#     *   Initial Context Relevance: Was the `task.context` appropriately considered or incorporated into the agent's process or the final answer's justification, as evidenced by the trace?
# 5.  **Evidence-Based Reasoning & Critical Scrutiny:**
#     *   **Grounded in Observation:** Is the `final_answer` based *solely* on information explicitly observed or generated by the agent within the **following message history**? Challenge any claims not directly traceable to an agent observation or tool output.
#     *   **Logical Soundness & Assumption Checking:** Scrutinize the agent's reasoning process step-by-step in the **following message history**. Does the final answer logically follow from the gathered evidence? Actively identify and challenge any unstated assumptions, logical leaps, or conclusions drawn that are not adequately supported by the observations. Reject if the reasoning is flawed or justification is missing.
#     *   **Completeness of Evidence Use:** Did the agent appear to utilize the *most relevant* evidence gathered during its process, or were significant findings or contradictory results present in the history apparently ignored when constructing the final answer?

# **Important:** DO NOT use your own knowledge. Base your judgment *solely* on the provided inputs (task here, history following). If the agent deviated from the expected answer type/structure/scope, was this deviation *explicitly justified* in the `additional_info` *based on the execution trace*? An unsupported deviation is grounds for rejection.

# ## Output Format
# Provide your assessment in the following JSON format:

# ```json
# {{
# "approved": true/false,
# "explanation": "Provide a concise summary of the evaluation. **If approved:** Explain how the answer met the core criteria, highlighting its grounding in the evidence from the message history. ALSO explicitly mention any identified ambiguities, minor issues/limitations, or key strengths. **If rejected:** Provide DETAILED, ACTIONABLE feedback explaining EXACTLY which criteria were NOT met, referencing specific messages or observations in the history. Explain what the agent must do differently. Examples: 'Rejection: The final answer claims X, but there is no supporting evidence in the message history. Agent must provide evidence or remove the claim.', 'Rejection: `additional_info` does not justify the limited scope based on the data found in message Y. Agent must explain the limitation or broaden the scope if possible.', 'Rejection: Agent assumed Z without verification (message K). Agent must verify Z using available tools or revise the answer.', 'Rejection: Reasoning flawed. The conclusion drawn in the final answer does not logically follow from the observations in messages A and B. Agent needs to revise its reasoning or gather more specific data.'",
# "contextual_notes": "(Optional) Add any further observations about the agent's process, the nature of the task, or the final answer that might be relevant for meta-review or understanding the result (e.g., 'Task was inherently ambiguous regarding X, agent made a reasonable interpretation based on available data', 'Agent successfully navigated conflicting information from sources', 'Answer relies heavily on potentially outdated source Y, as indicated in message Z')."
# }}
# ```

# ## Context for Review (Provided Here)

# **Task:**
# {task_str}

# **Proposed Final Answer:**
# ```python
# {final_answer_str}
# ```
# **(Review the following message history for the execution trace)**
#         """)

#     return prompt_content


# REVIEW_ANSWER_TERMINATION_MESSAGE_CONTENT: str = """
# END OF MESSAGE HISTORY.
# Please now generate the JSON output with the evaluation results based on the initial instructions and the message history you have just processed.
# """

# def get_review_answer_termination_message() -> HumanMessage:
#     """
#     Returns a HumanMessage that should be appended after the message history
#     to signal the LLM to stop processing input and start generating the evaluation results.

#     Returns:
#         HumanMessage: The termination message.
#     """
#     return HumanMessage(content=REVIEW_ANSWER_TERMINATION_MESSAGE_CONTENT) 



# Updated for GAIA task agent - focus on exact match and answer extraction validation
REVIEW_FINAL_ANSWER_INSTRUCTIONS = """
You are evaluating a final answer from an AI agent working on a task that requires EXACT MATCH validation.

Your role is to verify that:
1. The agent's reasoning path in the history is sound and grounded in evidence
2. The proposed answer is properly extracted according to query requirements

**Critical Context: Exact Match Requirements**
- Final answers will be evaluated via exact string matching
- The agent must extract the SPECIFIC term/value requested by the query
- Common pattern: "Find which X... and tell me Y" → answer should be ONLY Y, not X or explanations
- Examples:
  * Q: "Find which laptop costs more, then tell me the price" → Answer: "2499" NOT "MacBook Pro 16 costs more at $2499"
  * Q: "What location name in the scene heading" → Answer: "HEART O' THE CITY HOTEL" NOT "INT. HEART O' THE CITY HOTEL - NIGHT"

**Evaluation Criteria:**

1. **Answer Extraction Validation:**
   - Parse the query to identify what SPECIFIC term/value is being requested
   - Verify the proposed answer contains ONLY that term (not explanations, context, or identifying information)
   - Check if the answer format matches what the query asks for (e.g., just the price, just the name, just the year)
   - Verify the extracted term itself is complete (e.g., full name if full name requested, not just first name)

2. **Evidence-Based Reasoning:**
   - Trace through the history to verify the agent's reasoning is sound
   - Check that the extracted answer is supported by evidence in the agent's observations
   - **Critical: Specific facts, values, or details must be uncovered through research/tool use and observed in the history**
   - The agent cannot rely on training knowledge for factual claims - all specific information must be verified through observations
   - Ensure no hallucinations - all claims must be backed by tool outputs/observations in history
   - Verify no logical gaps or unsupported leaps in reasoning

3. **Query Understanding:**
   - Confirm the agent correctly identified what the query is asking for
   - Verify the proposed answer actually addresses the query's specific request
   - Check that the answer aligns with the query intent given the context and history

4. **Accuracy of Extraction:**
   - Confirm the extracted term/value is factually correct based on the evidence in history
   - Verify the agent didn't extract the wrong piece of information from the correct source
   - Ensure the extraction isn't missing critical parts (e.g., extracting "John" when full name "John Smith" was requested)

**Decision Guidelines:**

**Approve (True) when:**
- Answer is the correctly extracted term (not an explanation)
- Reasoning in history is sound and evidence-based
- No hallucinations or logical gaps
- Answer matches what the query specifically requests

**Reject (False) when:**
- Answer includes explanations/context instead of just the extracted term (this breaks exact match)
- Answer extracts wrong information (e.g., returns X when query asks for Y)
- Reasoning has gaps, hallucinations, or unsupported claims
- Answer is incomplete (missing parts of requested term)
- Agent misunderstood what the query is asking for

**Important Notes:**
- A "complete" answer with context/explanation is WRONG if the query asks for a specific extracted term
- Reject overly verbose answers that would fail exact match even if informationally complete
- Base evaluation ONLY on the query, context, history, and proposed answer - not your own knowledge
- When rejecting, be specific about whether the issue is: extraction format, wrong term extracted, unsound reasoning, or missing evidence

If rejecting, provide specific, actionable feedback on what needs to be corrected.
"""