# Vanilla ReAct Module

## Overview

The `VanillaReActModule` is a baseline implementation that wraps `dspy.ReAct` for benchmarking against the custom `TaskAgentModule`. Both modules share the same interface but use different architectures internally.

## Purpose

This module exists to:
1. **Benchmark Performance**: Compare the built-in `dspy.ReAct` against the custom LangGraph implementation
2. **Validate Architecture Choices**: Determine if custom routing, reflection, and review modules provide measurable improvements
3. **Establish Baseline**: Provide a simple, well-understood reference implementation

## Architecture Comparison

| Feature | TaskAgentModule | VanillaReActModule |
|---------|----------------|-------------------|
| **Core Engine** | Custom LangGraph with nodes | Built-in `dspy.ReAct` |
| **Routing** | Dynamic domain routing via DomainRouterModule | No routing - all tools always available |
| **Reflection** | Custom ReflectionModule with procedural memory | Built into `dspy.ReAct` |
| **Review** | ReviewFinalAnswerModule before returning | None - direct answer |
| **Format** | FormatFinalAnswerModule | Same (FormatFinalAnswerModule) |
| **Tool Organization** | Tools grouped by route, dynamically selected | All tools in flat list |
| **Browser Isolation** | Fresh BrowserUseAdapter per task | Same |
| **Code Execution** | CodeInterpreterConnection | Same |
| **Resource Cleanup** | via ReActAgent.close() | Direct cleanup in finally block |

## Key Differences

### 1. Tool Access Pattern

**TaskAgentModule:**
- Tools organized by domain (WIKIPEDIA, ARXIV, CODE, BROWSER_USE, MISC)
- DomainRouterModule selects appropriate route based on query
- Only tools from selected route available at each step
- Requires 3 LLM calls per cycle: reflection → routing → action

**VanillaReActModule:**
- All tools merged into single flat list (~30 unique tools)
- All tools available at every step
- No routing overhead
- Requires 1 LLM call per cycle: think + act

**Tool Handling (Both Modules):**
- ✅ **Browser Tools**: Real implementations via `BrowserUseAdapter.create_sync_tools()`
- ✅ **Code Execute**: Runtime function backed by `CodeInterpreterConnection`
- ✅ **Describe Tools**: Both use shared infrastructure from `exo/utils/describe_tool_utils.py`
  - Both use `fetch_and_validate_media()` for media fetching (cached file paths, 512-byte MIME detection)
  - Both use DSPy describe modules for rich media understanding
  - **TaskAgentModule**: Uses `DescribeImageModule`, `DescribeAudioModule`, `DescribePDFModule` with full agent state (procedural memory, facts, constraints, working plans, etc.)
  - **VanillaReActModule**: Uses `VanillaDescribeImageModule`, `VanillaDescribeAudioModule`, `VanillaDescribePDFModule` with only context parameter (agent decides what to pass per call)
  - Describe tools in vanilla agent accept `context` as tool parameter: `describe_image(url_or_path, context)`

### 2. Reflection & Memory

**TaskAgentModule:**
- Explicit ReflectionModule that:
  - Summarizes observations
  - Tracks facts, constraints, open questions, assumptions
  - Maintains procedural memory across cycles
- Dedicated node in graph

**VanillaReActModule:**
- Reflection built into `dspy.ReAct`
- Less structured, no explicit procedural memory
- Thought → Action pattern

### 3. Answer Review

**TaskAgentModule:**
- ReviewFinalAnswerModule checks answer before returning
- Can reject and send back to reflection
- Additional validation layer

**VanillaReActModule:**
- No review step
- Direct answer from ReAct → format → return

## Usage

### Running Evaluation with Vanilla ReAct

```bash
# Test with vanilla ReAct agent
python -m gaia.evaluate \\
    --levels 1 \\
    --num_samples 10 \\
    --num_threads 10 \\
    --agent_type vanilla

# Test with custom agent (default)
python -m gaia.evaluate \\
    --levels 1 \\
    --num_samples 10 \\
    --num_threads 10 \\
    --agent_type custom
```

### Programmatic Usage

```python
from exo.dspy_modules.vanilla_react_module import VanillaReActModule
import dspy
from exo.model_utils import get_default_lm

# Configure DSPy
dspy.configure(lm=get_default_lm())

# Create module
module = VanillaReActModule()

# Run task
result = module.forward(
    task_id="test_001",
    question="What is the capital of France?",
    context="",
    level=1,
    number_of_steps=2,
)

print(f"Answer: {result.answer}")
print(f"Error: {result.error}")
```

## Implementation Details

### Shared Infrastructure

Both modules use identical media fetching infrastructure:

- **`exo/utils/describe_tool_utils.py`**: Shared utilities extracted from `react_agent.py`
  - `fetch_and_validate_media()`: Uses cached file paths from `BrowserUseAdapter.fetch_binary()`
  - `verify_content_type()`: MIME type validation with magic bytes
  - `get_expected_mime_prefix()`: Maps tool names to expected MIME types
  - Handles both remote URLs (via browser adapter) and local file paths
  - Uses 512-byte sampling for MIME detection (memory optimization)

### Tool Collection

The `_collect_all_tools()` method:

1. Gets default route configuration from `create_default_route_config()`
2. Creates real browser tools via `browser_use_adapter.create_sync_tools()`
3. Creates runtime `code_execute` function backed by `code_interpreter`
4. **Creates describe tool wrappers** via `_create_describe_tools_vanilla()`:
   - Uses shared `fetch_and_validate_media()` from `exo/utils/describe_tool_utils.py`
   - Uses `VanillaDescribeImageModule`, `VanillaDescribeAudioModule`, `VanillaDescribePDFModule`
   - These inherit from `DescribeModule` base class with shared instructions
   - Tools accept `context` parameter: `describe_image(url_or_path, context)` - agent decides what context to pass
   - Returns descriptions as strings for dspy.ReAct
5. Merges all route tool maps into single dictionary
6. Handles duplicates (e.g., `describe_pdf` appears in ARXIV, BROWSER_USE, and MISC)
7. Replaces placeholder browser tools with real implementations
8. Replaces placeholder `code_execute` with runtime implementation
9. Replaces placeholder describe tools with vanilla module wrappers

### Vanilla Describe Modules

The vanilla describe modules follow the same pattern as full describe modules but with simpler signatures:

- **`VanillaBaseDescribeSignature`**: Base signature with just `context` and `description`
- **`VanillaDescribeImageSignature`**: Extends base, adds `image: dspy.Image`
- **`VanillaDescribeAudioSignature`**: Extends base, adds `audio: dspy.Audio`
- **`VanillaDescribePDFSignature`**: Extends base, adds `pdf: dspy.Image`

All modules inherit from `DescribeModule` base class and use shared instructions via `get_shared_vanilla_describe_instructions()`.

**Key difference**: Agent decides what context to pass per tool call:
```python
describe_image(url_or_path="https://example.com/image.jpg", context="Looking for date in corner")
```

vs TaskAgentModule which automatically includes full agent state (procedural memory, facts, constraints, etc.).

### Resource Management

Both modules use the same pattern:

```python
browser_use_adapter = BrowserUseAdapter(
    agent_id=f"task_{task_id}",
    cookie_file="/app/exo/tools/web/cookies.json",
    temp_dir=f"/app/data/.cache/browser_use_temp/{task_id}",
    headless=True,
)

code_interpreter = CodeInterpreterConnection(
    preload_variables={"__name__": "__main__"}
)

try:
    # ... execution ...
finally:
    browser_use_adapter.close()
    code_interpreter.close()
```

### Recursion Limit

Both modules calculate the same recursion limit:

```python
recursion_limit = max(5 * 5, number_of_steps * 2 * 5)
```

- Minimum: 25 steps (5 cycles × 5 steps/cycle)
- Otherwise: `number_of_steps × 2 × 5`

For `VanillaReActModule`, this is passed as `max_iters` to `dspy.ReAct`.

## Expected Performance Differences

### Advantages of VanillaReActModule
- **Simpler**: Fewer moving parts, easier to understand
- **Faster per cycle**: Only 1 LLM call vs 3
- **All tools available**: No routing errors or missed tools
- **Proven**: Uses well-tested `dspy.ReAct`

### Advantages of TaskAgentModule
- **Structured reasoning**: Explicit reflection and memory
- **Tool organization**: Reduces context size per call
- **Answer validation**: Review step catches errors
- **Optimizable**: More modules = more optimization points

## Benchmarking Considerations

When comparing results:

1. **Control for LLM**: Use same model for both
2. **Fair time limits**: Custom agent needs more time per cycle (3 LLM calls)
3. **Sample size**: Use sufficient samples for statistical significance
4. **Level distribution**: Both easier and harder problems
5. **MLflow tracking**: Compare metrics like:
   - Success rate
   - Average steps to solution
   - Total LLM calls
   - Execution time
   - Error types

## Future Improvements

Potential enhancements to VanillaReActModule:

1. **Tool filtering**: Create domain-specific variants with subset of tools
2. **Custom prompts**: Optimize the ReAct signature for GAIA tasks
3. **Memory injection**: Add procedural memory to context
4. **Review step**: Add post-processing validation

## File Locations

- **Module**: `/app/exo/dspy_modules/vanilla_react_module.py`
- **Vanilla Describe Modules**: `/app/exo/dspy_modules/describe/vanilla_describe.py`
- **Shared Utilities**: `/app/exo/utils/describe_tool_utils.py`
- **Evaluation**: `/app/gaia/evaluate.py`
- **Documentation**: `/app/VANILLA_REACT_MODULE.md`
- **Custom Agent**: `/app/exo/dspy_modules/task_agent_module.py`
- **Route Config**: `/app/exo/route_config.py`


