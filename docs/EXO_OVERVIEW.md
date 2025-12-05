# EXO: Technical Architecture Overview

## Table of Contents
- [Introduction](#introduction)
- [High-Level Architecture](#high-level-architecture)
- [Core Components](#core-components)
- [Agent Execution Flow](#agent-execution-flow)
- [Domain Specialization](#domain-specialization)
- [State Management](#state-management)
- [Resource Isolation](#resource-isolation)
- [Optimization & Compilation](#optimization--compilation)
- [Key Design Decisions](#key-design-decisions)

---

## Introduction

EXO is a ReAct-style AI agent system built on **DSPy** and **LangGraph** that combines:
- **LangGraph** for orchestration, state management, and cyclic graph execution
- **DSPy** for LLM interface abstraction, prompt optimization, and module composition
- **Domain-specialized modules** for different task types (web browsing, code execution, Wikipedia, arXiv, etc.)

The system is designed to solve complex, multi-step reasoning tasks like those in the GAIA benchmark, which require gathering information from multiple sources, reasoning over that information, synthesizing a final answer, and then formatting it for answer matching.

---

## High-Level Architecture

```
TaskAgentModule (DSPy wrapper)
    ├── Creates → ReActAgent (per-task LangGraph graph instance)
    │   ├── Nodes: reflection → domain_router → action → tool_executor
    │   ├── Manages → BrowserUseAdapter (isolated browser context)
    │   └── Manages → CodeInterpreterConnection (isolated code execution)
    │
    └── Post-processes → FormatFinalAnswerModule
```

**Key Abstraction Layers:**
1. **TaskAgentModule**: Top-level DSPy module, entry point for task execution
2. **ReActAgent**: A LangGraph graph that orchestrates the ReAct workflow and owns per-task resources
3. **LangGraph Nodes**: Individual processing steps (reflection, routing, action, tool execution)
4. **Domain Modules**: Specialized DSPy modules for different tool domains

---

## Core Components

### 1. TaskAgentModule (`exo/dspy_modules/task_agent_module.py`)

**Purpose**: DSPy wrapper that encapsulates the entire agent system and handles task-level concerns.

**Responsibilities:**
- Initialize shared modules (reflection, router, format modules)
- Configure routes and domain-specific action modules
- Create fresh `ReActAgent` instance per task (for resource isolation)
- Handle top-level error management and MLflow tracing
- Load optimized/distilled program weights

**Key Methods:**
- `forward()`: Main execution entry point
  - Sets recursion limits based on task difficulty (level × number_of_steps)
  - Creates isolated browser-use adapter for the task
  - Builds ReActAgent graph with per-task configuration
  - Invokes LangGraph workflow
  - Formats final answer using `FormatFinalAnswerModule`
  - Handles cleanup (browser, code interpreter)

**Resource Management:**
- Each task gets its own agent graph, code executor, and isolated browser.

---

### 2. ReActAgent (`exo/graphs/react_agent.py`)

**Purpose**: A LangGraph graph that orchestrates the ReAct workflow for a single task execution.

**Architecture Pattern**: ReAct (Reasoning + Acting) cycle
```
┌─────────────┐
│ reflection  │ ← Summarize observation, update agent understanding
└──────┬──────┘
       ↓
┌──────────────┐
│domain_router │ ← Select best route (browser, code, wikipedia, etc.)
└──────┬───────┘
       ↓
┌──────────────┐
│   action     │ ← Plan & construct tool call (domain-specific)
└──────┬───────┘
       ↓
┌───────────────┐
│tool_executor  │ ← Execute tool, get observation
└──────┬────────┘
       │
       └──→ Loop back to reflection (or END if final_answer)
```

**Key Properties:**
- `query`, `context`: Task inputs
- `reflection_module`: Summarizes observations, maintains agent memory
- `routes_config`: Dict mapping routes to action modules + tool maps
- `domain_router_module`: Selects appropriate route
- `browser_use_adapter`: Isolated browser context for this task
- `describe_*_modules`: Specialized modules for media description (images, audio, PDFs)
- `code_interpreter`: Isolated Python execution environment

**Initialization Flow:**
1. Create code interpreter with isolated namespace
2. Receive routes_config with placeholder browser tools
3. Create real browser tools from `browser_use_adapter`
4. Swap placeholder tools with real implementations (only for BROWSER_USE route)
5. Store task-specific routes_config with real browser tools

**Why Placeholder Tools?**
- DSPy optimization needs consistent tool schemas across all training examples
- Real browser tools are bound to a specific browser context (can't be shared)
- Solution: Use placeholder tools (correct schemas) during optimization, swap `.func` at runtime

---

### 3. LangGraph Nodes

Each node is a method on `ReActAgent` that processes the agent state and returns updates.

#### **Reflection Node** (`reflection_node`)

**Purpose**: Process latest observation and update agent's understanding.

**Inputs:**
- Latest observation (tool output)
- Previous action and reflection
- Agent history (complete cycles only)
- Procedural memory (accumulated learnings)

**Outputs (via `ReflectionStepSignature`):**
- `observation_summary`: Key takeaways from latest observation
- `facts`: Verified information from tool outputs (NOT from training data)
- `constraints`: Task requirements and limitations
- `open_questions`: What still needs investigation
- `assumptions`: Working beliefs to be verified
- `procedural_memory_update`: Optional learnings for future tasks

**Key Logic:**
- Uses `build_complete_history_items()` to include only complete cycles (reflection + router + action)
- Distinguishes between **facts** (from observations) and **assumptions** (from reasoning)
- Reflection becomes the agent's "working memory" for subsequent steps

#### **Domain Router Node** (`domain_router_node`)

**Purpose**: Select the best route/domain for the next action.

**Available Routes:**
- `BROWSER_USE`: Web browsing, interaction, form filling
- `WIKIPEDIA`: Structured Wikipedia queries, revision history
- `ARXIV`: Academic paper search and PDF interrogation
- `CODE`: Python code execution, data analysis, computation
- `MISC`: Media description (images, audio, PDFs), final answer submission

**Routing Heuristics** (from module instructions):
- Web interaction/viewing → `browser_use`
- Wikipedia-specific queries → `wikipedia`
- Academic papers → `arxiv`
- Computation/file processing/Python → `code`
- Image/audio/PDF processing or final answer → `misc`

**Inputs:**
- Current reflection state
- Available routes and their functions
- Recent history (last 5 cycles)
- Procedural memory

**Outputs (via `DomainRouteSignature`):**
- `route`: Selected route enum
- `route_rationale`: Why this route was chosen

#### **Action Node** (`action_node`)

**Purpose**: Plan the next action and construct the specific tool call.

**Key Design:** Consolidated action (planning + tool call in one step)
- Earlier design had separate plan and tool call steps
- Consolidated version allows domain specialists to directly generate specialized arguments
  - Code specialists write actual Python code
  - Browser specialists construct precise navigation commands
  - Wikipedia specialists craft structured queries

**Inputs:**
- Reflection state (facts, constraints, questions, assumptions)
- Route rationale from router
- Available functions for selected route
- Recent history

**Outputs (via `ActionSignature`):**
- `working_plan`: High-level strategy for completing the task
- `action_description`: Natural language description of this action
- `action_justification`: Why this action advances the plan
- `function_name`: Tool to call
- `arguments`: Complete arguments dict for the tool

**Route-Specific Modules:**
Each route has a specialized action module with domain-specific instructions:
- `CodeActionModule`: Writes executable Python code
- `BrowserUseActionModule`: Plans browser interactions
- `WikipediaActionModule`: Constructs structured Wikipedia queries
- `ArxivActionModule`: Crafts academic search queries
- `MiscActionModule`: Handles media description and final answers

#### **Tool Executor Node** (`tool_executor_node`)

**Purpose**: Execute the tool call and return observation (or end graph).

**Special Cases:**

1. **`final_answer` tool**: Ends the graph immediately
   - No review step (DISABLED for performance)
   - Answer goes to `FormatFinalAnswerModule` post-processing

2. **`describe_*` tools** (`describe_image`, `describe_audio`, `describe_pdf`):
   - Intercepted and handled specially with `handle_describe_call()`
   - Uses browser to fetch media data
   - Validates media type (MIME type checking)
   - Passes to appropriate describe module with full agent context
   - Returns rich description as observation

3. **`code_execute` tool**: 
   - Only available in CODE route
   - Uses isolated `CodeInterpreterConnection`
   - Returns execution logs as observation

4. **All other tools**: Direct execution with result returned as observation

**Control Flow:**
- Returns `Command(goto="reflection")` to continue the cycle
- Returns `Command(goto=END)` for final_answer
- Observation added to `observations_history`

---

## Domain Specialization

### Why Domain-Specific Modules?

Different task domains require different expertise:
- **Code domain**: Need to write syntactically correct, efficient Python
- **Browser domain**: Need to craft precise navigation/interaction strategies
- **Wikipedia domain**: Need to understand Wikipedia's structure (sections, revisions)
- **ArXiv domain**: Need to construct academic search queries, understand paper metadata

### Implementation Pattern

Each domain has:
1. **Action Module**: DSPy module that extends `ActionSignature` with domain-specific instructions
2. **Tool Map**: Dict of available tools for that domain
3. **Route Config**: Bundles action module + tool map + route enum

Example: CodeActionModule
```python
class CodeActionModule(dspy.Module):
    def __init__(self, route_tools: Dict[str, dspy.Tool]):
        # Domain-specific instructions for code planning and generation
        code_action_instructions = f"""
        {SHARED_ACTION_CONSOLIDATED_INSTRUCTIONS}
        
        **Code Action Module Specific Guidelines:**
        - Write executable Python code
        - Available packages: {AVAILABLE_PACKAGES}
        - Handle errors gracefully
        - Consider computation efficiency
        ...
        """
        
        base_predictor = BaseModule(
            signature=ActionSignature,
            instructions=code_action_instructions,
            module_type="code_action"
        )
        
        # Wrap with Refine for retry logic
        self.predict = dspy.Refine(
            module=base_predictor,
            N=3,
            reward_fn=create_action_metric(route_tools),
            threshold=1.0
        )
```

### Retry Logic with `dspy.Refine`

All critical modules (reflection, router, action) use `dspy.Refine` for automatic retries:
- Validates outputs using domain-specific metrics
- Retries up to N times if output is invalid
- Provides feedback to LLM about what was wrong

---

## State Management

### ReActAgentState (`exo/models/graph_states.py`)

LangGraph state object that accumulates agent history:

```python
class ReActAgentState(BaseModel):
    # Final outputs
    final_answer: Optional[JsonValue]
    error: Optional[str]
    
    # Accumulated learnings
    procedural_memory: Annotated[List[str], add]
    
    # History arrays (parallel, indexed by cycle)
    reflections_history: Annotated[List[ReflectionStepSignature], add]
    router_history: Annotated[List[DomainRouteSignature], add]
    actions_history: Annotated[List[ActionSignature], add]
    tool_calls_history: Annotated[List[ToolCall], add]
    observations_history: Annotated[List[str], add]
    
    # Disabled: final_answer_reviews_history
```

**Key Pattern**: All history fields use `Annotated[List[T], add]`
- LangGraph's `add` operator appends to lists
- Node updates return `{"history_field": [new_item]}` to append
- Enables tracking complete execution trace

**History Synchronization**: 
- `build_complete_history_items()` helper ensures only complete cycles are used
- Checks `min(len(reflections), len(router), len(actions))` to exclude incomplete cycles
- Critical for prompt consistency (don't show partial cycle to LLM)

---

## Resource Isolation

### Why Isolation?

Tasks can run concurrently and need isolated:
- Browser contexts (cookies, cache, sessions)
- Code execution environments (variables, imports)
- Temporary files (downloads, screenshots)

### Browser Isolation

**BrowserUseAdapter** (`exo/tools/web/browser_use_adapter.py`):
- Wraps `browser_use` library (Playwright-based browser automation)
- Each task gets unique browser context with isolated:
  - Cookies (loaded from shared file, but isolated during execution)
  - Temp directory for downloads (`/app/data/.cache/browser_use_temp/{task_id}/`)
  - Browser state (navigation history, localStorage)

**Lifecycle:**
1. Created in `TaskAgentModule.forward()` with unique `agent_id`
2. Passed to `ReActAgent` constructor
3. Real browser tools created via `adapter.create_sync_tools()`
4. Closed in `finally` block of `TaskAgentModule.forward()`

### Code Execution Isolation

**CodeInterpreterConnection** (`exo/graphs/code_interpreter.py`):
- Each agent gets isolated Python namespace
- Preloaded with authorized imports and variables
- Execution is synchronous (no concurrent writes to shared state)

**Lifecycle:**
1. Created in `ReActAgent.__init__()` with `preload_variables`
2. `code_execute` tool function wraps `interpreter.sync_execute_code()`
3. Closed in `agent.close()` method

---

## Optimization & Compilation

### DSPy Optimization

EXO uses DSPy's optimization capabilities to improve agent performance:

**What Gets Optimized:**
1. **Prompt engineering**: Instructions and few-shot examples for each module
2. **Module weights**: Which demonstrations work best for each domain
3. **Routing decisions**: Which route to select for different task types

**Optimization Process:**
1. Define metric functions (e.g., `reflection_metric`, `action_metric`)
2. Run agent on training examples
3. DSPy optimizer adjusts prompts/examples to maximize metric
4. Save compiled program to JSON

**Loading Compiled Programs:**
```python
module = TaskAgentModule()
module.load('/path/to/compiled/program.json')
```

**Available Versions:**
- `load_default()`: Standard optimized version (2025-11-07)
- `load_distilled()`: Distilled with feedback (2025-11-12)

### Distillation

GEPA generated instructions that performed worse than my initial instructions ("Unoptimized"). I attempted to "distill" them using Claude and manual editing.

---

## Key Design Decisions

### 1. Consolidated Action Module

**Old Design:** Separate planning and tool call steps
- `ActionPlanModule`: Decides high-level strategy
- `ActionToolCallModule`: Constructs specific tool call

**New Design:** Single consolidated action step
- Both planning and tool call in one module
- Domain specialists directly generate specialized arguments

**Rationale:**
- Reduces round-trips to LLM (latency + cost)
- Domain specialists better at direct generation (e.g., code writing)
- Simpler optimization (fewer modules to tune)

### 2. Placeholder Browser Tools

**Problem:** DSPy optimization needs consistent tool schemas, but real browser tools are bound to specific browser contexts.

**Solution:** 
- Define placeholder tools with correct schemas for optimization
- At runtime, swap placeholder `.func` with real implementation
- Happens in `ReActAgent.__init__()` per task

**Code:**
```python
# During optimization: placeholder tools
routes_config[RouteEnum.BROWSER_USE].tool_map = {
    "browser_navigate": placeholder_browser_navigate,  # Correct schema, dummy func
    ...
}

# At runtime: real tools
real_browser_tools = browser_use_adapter.create_sync_tools()
routes_config[RouteEnum.BROWSER_USE].tool_map = {
    **routes_config[RouteEnum.BROWSER_USE].tool_map,
    **real_browser_tools,  # Real implementations
}
```

### 3. Disabled Review Step

**Original Design:** After `final_answer` tool call, review node validates answer quality.

**Current Design:** Review node is commented out, `final_answer` goes directly to END.

**Rationale:** 
- Review step adds latency and cost
- Rejection loops can be expensive
- Post-processing with `FormatFinalAnswerModule` is sufficient

**Code Traces:** Search for `DISABLED:` comments in codebase.

### 4. Facts vs Assumptions

**Design Decision:** Reflection explicitly separates facts from assumptions.

**Facts:** Only information from tool observations (verified, grounded)
**Assumptions:** Everything else, including training data knowledge

**Rationale:**
- Prevents hallucination (LLM making up facts from training data)
- Forces agent to verify claims with tools
- Improves reliability on fact-intensive tasks

### 5. Procedural Memory

**Design:** Accumulates actionable insights across cycles.

**Purpose:** Learn from mistakes and successes within a task execution.

**Example Insights:**
- "Wikipedia search requires exact page titles"
- "Code errors often due to missing imports"
- "PDF interrogation more reliable than abstract"

**Implementation:**
- `procedural_memory_update` output from reflection
- Appended to `state.procedural_memory` using LangGraph's `add` operator
- Passed to subsequent reflections and actions as context

### 6. Recursion Limits

**Problem:** LangGraph cycles can run indefinitely without limit.

**Solution:** Calculate recursion limit based on task difficulty:
```python
number_of_nodes = 4  # reflection, router, action, tool_executor
recursion_limit = max(
    5 * number_of_nodes * 2,  # Minimum 5 cycles
    number_of_steps * 2 * number_of_nodes * 2  # Based on human steps
)
# Increase by 50% for each difficulty level over 1
recursion_limit = floor(recursion_limit * (1.0 + 0.5 * (level - 1)))
```

**Rationale:**
- Harder tasks need more cycles
- But can't run unbounded (cost + latency)
- Human step count is proxy for task complexity

---

## Summary

EXO is a sophisticated ReAct agent system that combines:

1. **LangGraph** for orchestration and state management
2. **DSPy** for prompt optimization and module composition
3. **Domain specialization** for task-specific expertise
4. **Resource isolation** for concurrent task execution
5. **Optimization/distillation** for improved performance

Key architectural patterns:
- **Per-task resource isolation** (browser, code interpreter)
- **Placeholder tools** for optimization, real tools at runtime
- **Consolidated action modules** for efficiency
- **Automatic retry logic** via `dspy.Refine`
- **Explicit fact/assumption separation** to prevent hallucination

The system is designed for complex, multi-step reasoning tasks that require gathering information from multiple sources, reasoning over that information, and synthesizing a final answer.


