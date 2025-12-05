# Agent Scaffold Architecture Outline

## Executive Summary

This codebase implements a **DSPy-optimizable ReAct (Reasoning + Acting) agent** designed for complex, multi-step question answering tasks. The system is built on top of **LangGraph** for state management and workflow orchestration, **DSPy** for prompt optimization, and integrates multiple specialized tools including browser automation, code execution, Wikipedia, arXiv, and web search.

The agent is evaluated and optimized on the **GAIA benchmark** (General AI Assistants) and uses **GEPA** (Generalized Evolutionary Prompt Adaptation) for automatic prompt optimization.

---

## Technical Summary

### Distinctive Features

#### 1. **Multi-Module DSPy Architecture with Full-Trace Optimization**
- **Standard approach**: Single prompt with tools, optimize via few-shot examples
- **This scaffold**: 7+ independent DSPy modules (Reflection, Router, 5+ domain Action modules, Review, Format), each with optimizable instructions
- **Custom GEPA adapter**: Extracts complete execution traces including all intermediate reasoning (reflection outputs, routing decisions, action plans) for rich optimization feedback
- **LLM-based component selection**: Automatically determines which modules need optimization based on trace analysis

#### 2. **Route-Based Tool Organization with Domain Specialization**
- **Standard approach**: Flat list of 20+ tools presented to agent every step
- **This scaffold**: Tools grouped into 5 routes (BROWSER_USE, WIKIPEDIA, CODE, ARXIV, MISC), each with a specialized action module
- **Two-level decision**: First route to domain (router), then specialized action within domain (domain expert)
- **Domain expertise**: Browser module knows about element indices and DOM structure; Code module knows about Python best practices; Wikipedia module knows about revision APIs
- **Benefits**: Reduced cognitive load (7 tools vs 20+), better optimization surface (optimize Wikipedia expert independently), domain-specific instructions

#### 3. **Structured Reflection with Epistemological Rigor**
- **Standard approach**: Free-form "thinking" or generic "observation summary"
- **This scaffold**: Explicit separation of:
  - **Facts**: Only from tool observations or previous facts (not LLM knowledge)
  - **Assumptions**: Working beliefs that need verification
  - **Constraints**: Hard requirements
  - **Open Questions**: Unresolved issues blocking progress
  - **Procedural Memory**: Accumulated insights about how to use tools effectively
- **Action validation**: Action module can check "is this based on fact or assumption?" and refuse to act on unverified assumptions
- **Optimization signal**: Clear structure enables better feedback ("reflection failed to identify constraint X")

#### 4. **Consolidated Action Modules (Planning + Execution)**
- **Standard approach**: Separate plan generation, then separate tool call construction
- **This scaffold**: Single module outputs `working_plan` + `action_description` + `action_justification` + `function_name` + `arguments` in one LLM call
- **Rationale**: Domain specialists should directly generate specialized arguments (code specialists write actual code, not "write code to do X" → separate tool call step)
- **Coherence**: Plan and execution are generated together, ensuring alignment
- **Efficiency**: One LLM call instead of two per cycle

#### 5. **Context-Aware Multimodal Processing**
- **Standard approach**: Generic image captioning ("a dog in a park")
- **This scaffold**: Describe modules receive full agent context:
  - Current query and what we're trying to solve
  - Reflection state (facts, constraints, open questions, working plan)
  - Previous action context
- **Result**: Targeted descriptions ("The chart shows GDP growth 1990-2000, with peak in 1995 at 4.2%" vs "a line chart")

#### 6. **LangGraph + DSPy Integration Pattern**
- **Challenge**: LangGraph expects imperative nodes, DSPy expects declarative modules
- **Solution**: 
  - LangGraph nodes call DSPy module.forward() and return state updates
  - ReActAgent class wraps the graph and manages per-task resources (browser, code interpreter)
  - TaskAgentModule (DSPy) wraps ReActAgent and exposes optimization interface
- **Benefits**: LangGraph handles state/checkpointing/control flow, DSPy handles prompt optimization
- **Resource management**: Per-task browser/interpreter isolation with proper cleanup

#### 7. **Browser Automation with Placeholder Tool Pattern**
- **Challenge**: Browser requires async event loop (can't create during DSPy module init), but module structure must be stable for optimization
- **Solution**: 
  - Create route_config with **placeholder tools** (correct schema, dummy implementation)
  - During task execution, swap placeholder with real browser-backed tools
  - Each task gets isolated browser context
- **Benefits**: Enables DSPy optimization (stable module structure) while maintaining runtime flexibility and isolation

#### 8. **Final Answer Quality Gate**
- **Standard approach**: Agent calls final_answer() and terminates
- **This scaffold**: 
  - Agent proposes answer via final_answer()
  - Dedicated ReviewFinalAnswerModule evaluates against query + history
  - If rejected, review feedback becomes next observation (agent can improve)
  - If approved, separate FormatFinalAnswerModule ensures correct format (no units, no articles, etc.)
- **Benefits**: Prevents premature termination, enables answer refinement, separates reasoning from formatting

#### 9. **Procedural Memory Within Task Execution**
- **Standard approach**: Cross-task learning via few-shot examples or system prompt
- **This scaffold**: Agent accumulates insights **during** task execution
- **Example**: "Wikipedia revision API requires YYYY-MM-DD format, not MM/DD/YYYY" added to procedural memory after error
- **Scope**: Persists across steps within same task (not across tasks)
- **Benefits**: Reduces repeated mistakes, learning from in-task failures

#### 10. **Retry Logic with Validation Metrics at Every Step**
- **Implementation**: Every DSPy module wrapped with `dspy.Refine(N=3, reward_fn=validation_metric)`
- **Metrics**:
  - `domain_router_metric`: Route must be in available options
  - `reflection_metric`: Required fields must be non-empty
  - `action_metric`: Function must exist, arguments must match schema
- **Benefits**: Prevents invalid outputs from reaching execution, automatic retry on validation failure

### Architecture Summary

```
LangGraph State Machine
  ├─ Reflection (DSPy module) → structured working memory
  ├─ Router (DSPy module) → domain selection
  ├─ Action (5 domain-specific DSPy modules) → plan + tool call
  ├─ Tool Executor → execution + observation
  └─ Review (DSPy module) → quality gate
  
DSPy Optimization (GEPA)
  ├─ Full-trace adapter → extract all reasoning steps
  ├─ Component selector → identify modules to optimize
  └─ Instruction evolution → improve prompts via execution feedback

Resource Management
  ├─ Per-task browser isolation (BrowserUseAdapter)
  ├─ Stateful code interpreter (CodeInterpreterConnection)
  └─ Proper cleanup on task completion/error
```

### When to Use This Pattern

**Good fit**:
- Complex multi-step tasks requiring different types of reasoning and tools
- Need for automatic optimization (don't want to manually tune prompts)
- Tasks where domain expertise improves performance (specialized modules)
- Requirements for structured reasoning and memory
- Need for quality control before final answers

**Overkill for**:
- Simple single-step QA
- Tasks with < 5 tools
- Cases where simple RAG or direct LLM call suffices
- Latency-critical applications (multi-module = multiple LLM calls per cycle)

---

## 1. High-Level Purpose

### What This Agent Does

The agent scaffold is designed to:
- Answer complex questions that require multi-step reasoning and tool use
- Navigate between different specialized domains (web browsing, code execution, research databases)
- Maintain structured memory (facts, constraints, open questions, assumptions) across execution
- Self-reflect on observations and adjust strategy dynamically
- Be automatically optimized via prompt engineering using execution traces

### Primary Use Case
Solving **GAIA benchmark tasks**: multi-modal, multi-step questions requiring:
- Web research (interactive browser automation)
- Code execution and computation
- Document/media analysis (PDFs, images, audio)
- Structured data extraction
- Fact verification across multiple sources

---

## 2. Core Architecture

### 2.1 System Layers

```
┌─────────────────────────────────────────────────────┐
│ TaskAgentModule (DSPy Module - Top Level)          │
│ - Wraps entire ReAct graph                          │
│ - Provides forward() interface for DSPy optimization│
│ - Manages browser/code interpreter lifecycle        │
└──────────────┬──────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────┐
│ ReActAgent (LangGraph StateGraph)                   │
│ ┌─────────────────────────────────────────────────┐ │
│ │ Reflection → Router → Action → Tool Executor    │ │
│ │      ▲                              │            │ │
│ │      └──────────────────────────────┘            │ │
│ │                    │                              │ │
│ │                    ▼                              │ │
│ │           Review Final Answer                    │ │
│ │                    │                              │ │
│ │              (approved?) → END                    │ │
│ └─────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────┐
│ Specialized DSPy Modules (Optimizable)              │
│ - ReflectionModule                                   │
│ - DomainRouterModule                                 │
│ - Domain Action Modules (per route)                 │
│ - ReviewFinalAnswerModule                            │
│ - FormatFinalAnswerModule                            │
│ - Describe Modules (Image/Audio/PDF)                 │
└──────────────┬──────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────┐
│ Tools & Infrastructure                               │
│ - BrowserUseAdapter (browser automation)             │
│ - CodeInterpreterConnection (Python execution)       │
│ - Wikipedia/ArXiv/Web Search tools                   │
│ - Media description tools (LLM-based)                │
└─────────────────────────────────────────────────────┘
```

### 2.2 State Management

**ReActAgentState** (Pydantic + LangGraph):
- **Procedural Memory**: Accumulated insights about how to use tools effectively
- **History Lists** (all append-only with `Annotated[List[T], add]`):
  - `reflections_history`: Agent's understanding evolution
  - `router_history`: Domain routing decisions
  - `actions_history`: Planned actions with justifications
  - `tool_calls_history`: Actual tool invocations
  - `observations_history`: Tool execution results
  - `final_answer_reviews_history`: Review attempts
- **Current State**:
  - `final_answer`: Approved answer
  - `proposed_final_answer`: Answer pending review
  - `error`: Fatal error message

---

## 3. Agent Execution Flow

### 3.1 The ReAct Loop

```
┌──────────────┐
│ REFLECTION   │ → Summarize last observation
│              │   Update facts/constraints/questions/assumptions
│              │   Add procedural memory insight (optional)
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ ROUTER       │ → Select domain route based on:
│              │   - Current facts/constraints/questions
│              │   - Available routes (Wikipedia, Code, Browser, ArXiv, Misc)
│              │   - Route rationale
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ ACTION       │ → Domain-specific action module:
│ (Consolidated│   - Create working plan
│  Planning +  │   - Describe next action
│  Tool Call)  │   - Select function and construct arguments
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ TOOL         │ → Execute the tool call
│ EXECUTOR     │   - If final_answer → Review
│              │   - Else → Reflection (loop)
└──────┬───────┘
       │
       ▼
    (loops back to Reflection OR goes to Review)
```

### 3.2 Special Node: Final Answer Review

When agent calls `final_answer(answer)`:
1. Tool executor routes to **Review Final Answer** node
2. ReviewFinalAnswerModule evaluates if answer is correct/complete
3. If **approved**: Flow ends with `final_answer` set
4. If **rejected**: Returns to Reflection with review feedback as observation

### 3.3 Termination

Graph ends when:
- Final answer is approved by review module
- Recursion limit reached (dynamically set: `max(25, num_human_steps * 2 * 5)`)
- Fatal error occurs

---

## 4. Key Components

### 4.1 DSPy Modules (All Optimizable)

Each module is a `dspy.Module` with a specific `Signature` defining inputs/outputs:

#### **ReflectionModule**
- **Input**: Query, context, history, previous reflection state, latest observation
- **Output**: 
  - `observation_summary`: What happened in last step
  - `facts/constraints/open_questions/assumptions`: Updated understanding
  - `procedural_memory_update`: Optional learning
- **Design**: Wrapped with `dspy.Refine` for retry on invalid outputs
- **Purpose**: Maintain structured working memory, learn from observations

#### **DomainRouterModule**
- **Input**: Query, reflection outputs, available routes with their tools
- **Output**: 
  - `route`: Selected route (enum: BROWSER_USE, WIKIPEDIA, CODE, ARXIV, MISC)
  - `route_rationale`: Why this route
- **Design**: Wrapped with `dspy.Refine` + custom metric for route validation
- **Purpose**: Select appropriate domain based on current understanding

#### **Domain Action Modules** (one per route)
Examples: `BrowserUseActionModule`, `CodeActionModule`, `WikipediaActionModule`

- **Input**: Query, reflection state, route rationale, available functions, history
- **Output**:
  - `working_plan`: High-level strategy
  - `action_description`: What this action does
  - `action_justification`: Why this action
  - `function_name`: Tool to call
  - `arguments`: Complete tool arguments
- **Design**: 
  - Consolidated planning + tool call in single LLM invocation
  - Domain-specific instructions (e.g., browser element indices, code best practices)
  - Wrapped with `dspy.Refine` + route-specific validation metric
- **Purpose**: Generate specialized, domain-appropriate actions

#### **ReviewFinalAnswerModule**
- **Input**: Proposed answer, query, context, full history
- **Output**:
  - `approved`: Boolean decision
  - `explanation`: Detailed review reasoning
- **Purpose**: Quality gate before accepting final answer

#### **FormatFinalAnswerModule**
- **Input**: Question, raw answer
- **Output**: `formatted_answer` matching GAIA format requirements
- **Purpose**: Ensure answer format matches evaluation criteria

#### **Describe Modules** (Image/Audio/PDF)
- **Input**: Media data, agent context (query, reflection state, working plan)
- **Output**: `description` of media content
- **Design**: Context-aware descriptions based on current task needs
- **Purpose**: Extract relevant information from multimodal inputs

### 4.2 Route Configuration System

**Routes** organize tools into functional groups:

```python
RouteEnum:
- BROWSER_USE: Interactive web browsing + content extraction
- WIKIPEDIA: Wikipedia search, content, revisions
- CODE: Python code execution
- ARXIV: Academic paper search
- MISC: Media description + final_answer
```

Each route has:
- `tool_map`: Dict[str, dspy.Tool] - Available tools for this route
- `action_module`: Domain-specific action planning module
- Route-specific instructions embedded in action module

**Design Decision**: Route-level tool grouping allows:
- Specialized action modules with domain expertise
- Reduced tool choice complexity per step
- Better optimization via domain-specific instructions

### 4.3 Tool Infrastructure

#### **BrowserUseAdapter**
- **Technology**: Wraps `browser_use` library (async Playwright-based automation)
- **Features**:
  - Headless/headed browser with cookie persistence
  - Interactive element indexing: `[1]<button>Submit</button>`
  - Actions: click, input_text, scroll, navigate, extract_content
  - Content extraction modes: clean markdown, raw HTML, trafilatura
  - Binary fetching for media (images, PDFs, audio)
  - Disk cache for binary downloads
- **Design Decisions**:
  - Sync wrappers around async tools (agent is sync)
  - Per-task browser isolation (separate context per agent)
  - Placeholder tools during module creation, swapped to real instances at runtime
  - Semaphore-controlled browser startup to avoid CDP contention

#### **CodeInterpreterConnection**
- **Technology**: `smolagents.LocalPythonExecutor` with thread pool
- **Features**:
  - Stateful Python REPL (variables persist across calls)
  - Authorized imports whitelist
  - Print output capture
  - Timeout handling (default 10s)
  - MLflow context propagation to execution threads
- **Design Decisions**:
  - Single code execution tool (vs. multiple specialized tools)
  - Exception handling returns errors as observations
  - Removed math functions from global scope (use `math.` module)
  - Graceful SystemExit handling

#### **Other Tools**
- **Wikipedia**: Search, get content, list sections, get section, revision history
- **ArXiv**: Search academic papers
- **Web Search**: Tavily API for web search
- **Describe Tools**: LLM-based description of images/audio/PDFs with agent context

### 4.4 History Management

**HistoryItem** structure for agent memory:
```python
{
  observation_summary: str,      # What was observed
  working_plan: str,             # Current strategy
  selected_route: str,           # Which domain
  route_rationale: str,          # Why that domain
  action_description: str,       # What action taken
  action_justification: str,     # Why that action
}
```

**Complete Cycles Only**: Only full reflection→router→action cycles are included in history (partial incomplete cycles are excluded).

**History Limiting**: Most modules limit to last 5 history items to manage context size.

---

## 5. Optimization System

### 5.1 DSPy + GEPA Integration

**GEPA** (Generalized Evolutionary Prompt Adaptation):
- Evolutionary optimization of prompt instructions
- Uses execution traces to generate feedback
- Iteratively proposes, evaluates, and merges instruction improvements

**FullTraceGEPA** (Custom Implementation):
- `DspyFullTraceInstructionAdapter`: Extracts full execution trace including reflection/router/action outputs
- `FullTraceComponentSelector`: LLM-based selection of which modules to optimize
- Enables optimization of complex multi-module agents

### 5.2 Optimization Workflow

```
1. Execute agent on training examples
2. Collect traces (inputs, outputs, metrics)
3. GEPA reflection step:
   - Analyze failed/suboptimal traces
   - Generate instruction improvement proposals
   - Target specific modules for update
4. Evaluate candidates on validation set
5. Merge best performing instructions
6. Iterate
```

**gaia/optimize/optimize_program.py**:
- Loads GAIA dataset (train/val split)
- Filters by difficulty level, tool requirements
- Runs GEPA optimization
- Saves compiled modules with optimized instructions

### 5.3 Metrics & Validation

**Reward Functions** (for dspy.Refine retry logic):
- `domain_router_metric`: Validates route is in available options
- `reflection_metric`: Ensures required fields are present
- `create_action_metric`: Validates function exists and arguments match schema

**Program Metric** (`gaia_metric_with_feedback`):
- Exact match against GAIA ground truth
- Feedback generation for GEPA reflection
- Binary score: 0.0 (wrong) or 1.0 (correct)

### 5.4 Module Persistence

Compiled modules saved to:
- `/app/exo/dspy_modules/compiled/task_agent/{timestamp}.json`
- `/app/exo/dspy_modules/compiled/format_final_answer/{timestamp}.json`
- Individual action modules: `/app/exo/dspy_modules/compiled/action/{route}/{timestamp}.json`

**TaskAgentModule.load_default()** loads pre-optimized modules.

---

## 6. Design Decisions & Rationale

### 6.1 Architectural Choices

#### **Why LangGraph + DSPy?**
- **LangGraph**: Provides state management, checkpointing, and explicit control flow for multi-step agents
- **DSPy**: Enables automatic prompt optimization without manual engineering
- **Synergy**: LangGraph handles execution orchestration, DSPy optimizes the reasoning within each node

**Rationale**:
- Reduces LLM calls (cost + latency)
- Domain specialists can directly generate specialized arguments (e.g., code specialists write actual code)
- Maintains coherence between plan and execution
- Simpler optimization surface

#### **Why Route-Based Tool Organization?**
**Alternative**: Single flat tool list for all domains
**Chosen**: Grouped tools by domain with specialized action modules

**Rationale**:
- Reduces tool choice complexity (7 tools vs 20+ tools)
- Enables domain-specific instructions and expertise
- Better optimization (can tune Wikipedia specialist independently of code specialist)
- Mirrors human problem-solving (decide approach, then execute within that approach)

#### **Why Structured Reflection?**
Facts/Constraints/Questions/Assumptions separation instead of free-form thinking

**Rationale**:
- Forces clear distinction between verified facts vs. assumptions
- Enables downstream modules to reason about uncertainty
- Prevents assumption-based tool calls (action module can check "is this based on assumption?")
- Provides optimization signal (better reflection → better actions)

#### **Why Procedural Memory?**
Accumulates insights across steps

**Rationale**:
- Agent learns "how" to use tools effectively during execution
- Persistent learnings (e.g., "Wikipedia revisions API requires YYYY-MM-DD format")
- Reduces repeated mistakes within same task

### 6.2 Browser Architecture

#### **Why BrowserUseAdapter?**
**Alternative**: Direct Playwright/Selenium, or browser_use agent
**Chosen**: Sync wrapper around browser_use library

**Rationale**:
- browser_use provides high-level actions already (not just low-level CDP)
- Maintains compatibility with DSPy's sync execution model
- Agent retains full control (not delegating to browser_use agent)
- Reuses browser_use's DOM formatting and element indexing

### 6.3 Code Execution

#### **Why LocalPythonExecutor vs. Docker Sandbox?**
**Chosen**: smolagents LocalPythonExecutor with import whitelist

**Rationale**:
- Faster (no container startup overhead)
- Stateful REPL (variables persist)
- "Good enough" security for trusted eval environment
- Can be swapped for sandboxed executor in production

### 6.4 Final Answer Flow

#### **Why Separate Review Step?**
**Alternative**: Agent self-determines when answer is ready
**Chosen**: Dedicated review module with approval gate

**Rationale**:
- Separate concern: "generate answer" vs. "verify answer"
- Can optimize review independently
- Prevents premature termination
- Review feedback becomes observation (agent can improve)

#### **Why Format Final Answer Module?**
**Chosen**: Dedicated formatting step after approval

**Rationale**:
- GAIA has strict format requirements (no units, no articles, etc.)
- Separate formatting from reasoning improves optimization
- Can optimize formatting independently with format-specific examples

---

## 7. Features & Capabilities

### 7.1 Multi-Modal Understanding
- **Images**: LLM-based description via `describe_image` (uses vision model)
- **Audio**: Transcription + description via `describe_audio`
- **PDFs**: Page-by-page image description via `describe_pdf`
- **Context-Aware**: Descriptions consider current query and working plan

### 7.2 Interactive Browser Automation
- Element-indexed DOM interaction
- Content extraction (markdown/HTML)
- Multi-tab management
- Screenshot capture
- File upload/download
- Cookie persistence across tasks

### 7.3 Code Execution & Computation
- Stateful Python REPL
- Library imports (pandas, numpy, requests, etc.)
- File I/O within container
- Matplotlib/visualization support
- Error handling with full tracebacks

### 7.4 Research Tools
- **Wikipedia**: Full content access, section retrieval, revision history
- **ArXiv**: Academic paper search with metadata
- **Web Search**: Tavily API with snippet extraction

### 7.5 Memory & Reasoning
- **Working Memory**: Facts, constraints, questions, assumptions
- **Procedural Memory**: Accumulated insights about tool usage
- **History**: Complete trace of reasoning and actions
- **Self-Reflection**: After every observation

### 7.6 Quality Control
- Final answer review with rejection feedback
- Format validation and correction
- Retry logic on module failures (dspy.Refine)
- Tool argument validation

### 7.7 Observability
- **MLflow**: Automatic trace logging for all executions
- **Logging**: Structured logs with node-level context
- **Checkpointing**: LangGraph state persistence (optional)
- **Metrics**: Per-module metrics for optimization

---

## 8. Optimization & Evaluation

### 8.1 GAIA Benchmark Integration

**Dataset**: `/app/gaia/dataset/`
- Train/validation splits by difficulty (Level 1, 2, 3)
- Questions with ground truth answers
- File attachments (images, audio, documents)
- Tool requirement annotations

**Evaluation**: `gaia.evaluate`
- Runs agent on test questions
- Exact match scoring
- Saves results with traces

**Optimization**: `gaia.optimize`
- GEPA-based prompt optimization
- Curriculum learning (filter by level, tool type)
- Multi-iteration optimization
- Saves compiled modules

### 8.2 Optimization Configuration

**Key Parameters**:
- `max_full_evals`: Total program evaluations budget
- `reflection_minibatch_size`: Examples per GEPA reflection
- `num_threads`: Parallel evaluation
- `auto`: Preset budgets (light/medium/heavy)

**Filtering**:
- `--levels`: Difficulty levels to include
- `--tools_whitelist`: Only tasks using specific tools
- `--include_tools`: Add specific tool categories

**Iterative Optimization**:
- `--num_iterations`: Run optimization multiple times on same dataset
- Each iteration starts from previous best

### 8.3 Module-Specific Optimization

**Which Modules Are Optimized?**
- TaskAgentModule (contains all submodules)
- FormatFinalAnswerModule (separate optimization)

**What Gets Optimized?**
- Instructions (system prompts) for each DSPy module
- Demonstrations (few-shot examples) - though current implementation focuses on instructions

**What Stays Fixed?**
- Module structure (signatures, input/output fields)
- Tool definitions
- Route configuration
- Code logic

---

## 9. Technology Stack

### 9.1 Core Frameworks
- **LangGraph**: State machine and workflow orchestration
- **DSPy**: Prompt optimization and modular LM programming
- **Pydantic**: Data validation and serialization

### 9.2 LLM Integration
- **Primary LM**: Configurable (GPT-4, Claude, DeepSeek, etc.)
- **Multimodal LM**: For image/audio/PDF description
- **Reflection LM**: For GEPA optimization (can be different from primary)

### 9.3 Browser Automation
- **browser_use**: High-level browser automation
- **Playwright**: Underlying browser control
- **Trafilatura**: Content extraction from HTML

### 9.4 Code Execution
- **smolagents**: LocalPythonExecutor for sandboxed code
- **concurrent.futures**: Thread pool for async execution

### 9.5 Development Tools
- **MLflow**: Experiment tracking and trace logging
- **pytest**: Testing framework
- **Docker**: Containerization and deployment
- **uv**: Fast Python package management

### 9.6 External APIs
- **Tavily**: Web search API
- **OpenAI/Anthropic/DeepSeek**: LLM providers
- **Wikipedia API**: Direct article access
- **ArXiv API**: Academic paper search

---

## 10. File Organization

```
/app/
├── exo/                          # Core agent implementation
│   ├── dspy_modules/             # All DSPy modules
│   │   ├── task_agent_module.py  # Top-level wrapper
│   │   ├── reflection_module.py
│   │   ├── domain_router.py
│   │   ├── review_final_answer_module.py
│   │   ├── format_final_answer_module.py
│   │   ├── domain_modules/       # Route-specific action modules
│   │   │   ├── browser_use.py
│   │   │   ├── code.py
│   │   │   ├── wikipedia.py
│   │   │   ├── arxiv.py
│   │   │   └── misc.py
│   │   ├── describe/             # Media description modules
│   │   │   ├── describe_image.py
│   │   │   ├── describe_audio.py
│   │   │   └── describe_pdf.py
│   │   └── compiled/             # Saved optimized modules
│   ├── graphs/
│   │   ├── react_agent.py        # Main ReAct graph
│   │   └── code_interpreter.py   # Code execution
│   ├── models/
│   │   ├── base.py               # Core data models
│   │   ├── graph_states.py       # LangGraph state
│   │   └── signatures/           # DSPy signatures
│   ├── tools/                    # All tool implementations
│   │   ├── all_tools.py          # Tool registry
│   │   ├── web/                  # Browser tools
│   │   │   ├── browser_use_adapter.py
│   │   │   ├── search.py
│   │   │   └── fetch_webpage.py
│   │   ├── wiki.py
│   │   ├── arxiv.py
│   │   ├── code_execute.py
│   │   └── describe.py
│   ├── route_config.py           # Route definitions
│   └── gepa/                     # Custom GEPA implementation
│       └── teleprompt.py
├── gaia/                         # GAIA benchmark integration
│   ├── dataset/                  # Dataset loading
│   ├── evaluate.py               # Evaluation script
│   ├── optimize/
│   │   └── optimize_program.py   # Optimization script
│   └── metrics/                  # Scoring functions
├── tests/                        # Unit and integration tests
├── data/                         # Runtime data
│   ├── mlflow.db                 # Experiment tracking
│   ├── logs/                     # Execution logs
│   └── compiled_dspy_modules/    # Saved modules
└── requirements.txt
```

---

## 11. Execution Examples

### 11.1 Running Evaluation

```bash
# Evaluate on 10 random GAIA validation samples
python -m gaia.evaluate --num_samples 10 --num_threads 10
```

### 11.2 Running Optimization

```bash
# Optimize on Level 1 tasks with browser/search tools
python -m gaia.optimize.optimize_program \
  --levels 1 \
  --num_val_samples 10 \
  --max_full_evals 5 \
  --random_state 42 \
  --num_threads 10 \
  --reflection_minibatch_size 3 \
  --tools_whitelist web_browser search_engine
```

### 11.3 Loading Optimized Module

```python
from exo.dspy_modules.task_agent_module import TaskAgentModule

# Load default pre-optimized module
module = TaskAgentModule.load_default()

# Run on a task
result = module(
    task_id="test_001",
    question="What is the capital of France?",
    context="",
    level=1,
    number_of_steps=5
)
print(result.answer)  # "Paris"
```

---

## 12. Design Philosophy

### 12.1 Optimization-First Design
Every component is designed to be optimizable:
- All reasoning is in DSPy modules with editable instructions
- Clear separation of concerns (reflection, routing, action, review)
- Metrics and validation at every step
- Traceable execution for feedback generation

### 12.2 Modularity & Composability
- Domain modules are independent and swappable
- Tools are registered in a central registry
- Routes organize tools into coherent groups
- State is explicit and serializable

### 12.3 Production-Ready Patterns
- Resource cleanup (browser, code interpreter)
- Graceful error handling
- Timeout protection
- Parallel execution safety
- Comprehensive logging and tracing

### 12.4 Scalability Considerations
- Disk caching for expensive operations (binary fetches)
- Thread pool for code execution
- Semaphore-controlled resource acquisition (browsers)
- Configurable recursion limits
- MLflow for experiment tracking at scale

---

## 13. Known Limitations & Trade-offs

### 13.1 Current Limitations
- **Sync-only execution**: No async/await despite underlying tools supporting it (DSPy constraint)
- **Browser concurrency**: Limited concurrent browser starts to avoid CDP conflicts
- **Code safety**: Import whitelist only, not full sandboxing
- **Memory growth**: History accumulates within task (mitigated by limiting to last N items)
- **Token costs**: Multiple LLM calls per cycle (reflection, router, action)

### 13.2 Design Trade-offs

#### **Structured vs. Free-form Reflection**
- ✅ Clear reasoning structure, better optimization signal
- ❌ More verbose, may miss nuanced insights

#### **Route-based vs. Flat Tool Access**
- ✅ Specialized domain modules, reduced complexity
- ❌ Agent can't use tools from multiple domains in one step

#### **Consolidated Action Module**
- ✅ Fewer LLM calls, coherent plan+execution
- ❌ Larger output space, harder to optimize

#### **Browser Isolation**
- ✅ Clean state, parallel safety
- ❌ Higher resource usage, startup latency

### 13.3 Future Improvement Directions
- Async execution support
- Multi-domain tool mixing per step
- Hierarchical memory compression
- Cost-aware action selection
- Dynamic route addition
- Streaming output for long-running tasks

---

## 14. Key Insights & Innovations

### 14.1 Unique Contributions

1. **Full-trace GEPA optimization**: Custom adapter extracts complete execution traces including intermediate reasoning for optimization feedback

2. **Context-aware media description**: Describe modules receive full agent context (query, reflection state, working plan) instead of generic descriptions

3. **Procedural memory**: Agent accumulates tool-use insights during execution, not just cross-task

4. **Assumption tracking**: Explicit separation of facts vs. assumptions prevents assumption-based actions

5. **Route-level specialization**: Domain action modules with specialized instructions enable expertise

6. **Placeholder tool pattern**: Enables DSPy optimization while maintaining runtime flexibility (browser tools)

### 14.2 Lessons Learned (Embedded in Design)

- **Filter to complete cycles**: Including partial history items hurts performance (build_complete_history_items)
- **Limit history size**: Full history creates token bloat, last 5 items sufficient
- **Retry with metrics**: dspy.Refine + validation metrics prevent invalid outputs
- **Browser startup contention**: Semaphore prevents CDP conflicts during parallel browser launches
- **Deep copy warnings**: BrowserUseAdapter contains threading primitives; custom logging filter suppresses false warnings
- **Code timeout needed**: Without timeout, runaway code blocks evaluation

---

## 15. Success Metrics

### 15.1 Task Performance
- **Primary**: GAIA benchmark accuracy (exact match)
- **Secondary**: 
  - Steps to solution
  - Tool usage efficiency
  - Error rate by tool type

### 15.2 Optimization Metrics
- **Improvement**: Validation accuracy delta pre/post optimization
- **Efficiency**: Number of evals to reach target performance
- **Stability**: Performance variance across runs

### 15.3 System Metrics
- **Latency**: Time to first action, time to final answer
- **Cost**: Total tokens, API costs per task
- **Reliability**: Success rate, timeout rate, error rate

---

## Conclusion

This agent scaffold represents a sophisticated integration of **modern agentic AI techniques**:
- **ReAct pattern** for reasoning + acting
- **LangGraph** for state management
- **DSPy** for automatic prompt optimization
- **Specialized domain modules** for expertise
- **Structured memory** for maintaining understanding

The architecture prioritizes **optimizability** while maintaining **production-ready patterns** (resource management, error handling, observability). The modular design allows independent optimization of components while the route-based organization provides natural domain specialization.

The system is actively used for **GAIA benchmark optimization**, achieving competitive performance through iterative prompt engineering via GEPA, demonstrating the effectiveness of the optimization-first design philosophy.

