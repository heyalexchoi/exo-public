# DSPy GEPA Integration Overview

## Introduction

This document explains how GEPA (Gradient-free Evolutionary Prompt Adaptation) integrates with DSPy, focusing on the `DspyAdapter` implementation and the reflective dataset mechanism.

## TL;DR: Critical Implementation Facts

1. **Span vs Trace**: A **span** is ONE predictor invocation `(predictor, inputs, outputs)`. A **trace** is a list of ALL spans for one example's execution.

2. **One span per trajectory**: Even if a predictor is invoked multiple times in a trajectory, only ONE span is selected to create ONE reflective example.

3. **Dataset size**: Minibatch size N → at most N examples per predictor (not N × invocations).

4. **Selection priority**: Failed spans first, then random selection from valid spans.

5. **Feedback context**: User metrics receive the full trace but generate feedback about ONE specific span.

## Data Structures

```python
# DSPyTrace type definition (gepa_utils.py line 25)
DSPyTrace = list[tuple[Any, dict[str, Any], Prediction]]

# Span: Single predictor invocation
span = (predictor_object, inputs_dict, outputs_prediction)

# Trace: ALL spans for one example
trace = [
    (predictor_A, inputs_A, outputs_A),    # Span 1
    (predictor_B, inputs_B, outputs_B),    # Span 2
    (predictor_A, inputs_A2, outputs_A2),  # Span 3 (predictor_A invoked again)
]

# Trajectory: One example's execution with metadata
trajectory = {
    "trace": trace,                    # Full trace (list of spans)
    "example": Example(...),           # Input
    "prediction": Prediction(...),     # Output
    "score": 0.5                       # Module-level score
}

# EvaluationBatch: Minibatch of N trajectories
eval_batch = EvaluationBatch(
    trajectories=[trajectory1, ..., trajectoryN],  # N items
    outputs=[...],
    scores=[...]
)

# Reflective Dataset: Per-predictor examples for learning
reflective_dataset = {
    "predictor_A": [
        {
            "Inputs": {...},           # From ONE span
            "Generated Outputs": {...}, # From ONE span
            "Feedback": "..."          # About ONE span
        },
        # ... ≤N examples (at most one per trajectory)
    ],
}
```

**Key constraint**: Each reflective example = ONE span from ONE trajectory.

## How GEPA Works with DSPy

### Initialization

1. User creates GEPA optimizer with:
   - Metric function: `metric(gold, pred, trace, pred_name, pred_trace) -> float | ScoreWithFeedback`
   - Reflection LM for generating improved instructions
   - Budget parameters and optimization settings

2. During `compile()`:
   - Creates **feedback map**: Maps each predictor name to a feedback function
   - Instantiates `DspyAdapter` with student module, metric, feedback map
   - Runs GEPA optimization engine

### The Feedback Map

For each predictor, GEPA creates a feedback function (`gepa.py` lines 460-487):

```python
def feedback_fn(predictor_output, predictor_inputs, module_inputs, 
                module_outputs, captured_trace) -> ScoreWithFeedback:
    # Single-span trace for this predictor
    trace_for_pred = [(predictor, predictor_inputs, predictor_output)]
    
    # Call user's metric with predictor context
    result = metric_fn(module_inputs, module_outputs, captured_trace, 
                       pred_name, trace_for_pred)
    
    # Ensure feedback text exists
    if hasattr(result, "feedback"):
        return result
    else:
        return {"score": result, "feedback": f"This trajectory got a score of {result}."}
```

This enables predictor-level feedback while the metric evaluates the entire module.

## The Reflective Dataset

The reflective dataset is a structured collection of **failed or suboptimal execution examples** with feedback. It's the primary input for GEPA's reflection LM to propose improved instructions.

### Algorithm: `make_reflective_dataset` (gepa_utils.py lines 161-275)

**Inputs:**
- `candidate`: Current instructions (dict: predictor_name → instruction_text)
- `eval_batch`: Minibatch with N trajectories
- `components_to_update`: Predictor names to optimize

**Process:**

```python
reflective_dataset = {}

for predictor_name in components_to_update:  # P predictors
    predictor_examples = []
    
    for trajectory in eval_batch.trajectories:  # N trajectories
        full_trace = trajectory["trace"]  # List of ALL spans
        
        # Filter to spans for this predictor
        relevant_spans = [s for s in full_trace if s[0].signature.equals(predictor.signature)]
        
        if len(relevant_spans) == 0:
            continue  # Skip if predictor not invoked
        
        # SELECT ONE SPAN from this trajectory
        # Priority 1: Failed spans (FailedPrediction)
        # Priority 2: Skip if no failed span but module failed
        # Priority 3: Random selection from valid spans
        selected_span = select_span(relevant_spans, trajectory["prediction"])
        
        # Extract from selected span
        inputs = selected_span[1]
        outputs = selected_span[2]
        
        # Process inputs (History formatting, Type preservation, stringification)
        processed_inputs = process_inputs(inputs)
        processed_outputs = process_outputs(outputs)
        
        # Generate feedback
        feedback = generate_feedback(
            predictor_name, inputs, outputs,
            trajectory["example"], trajectory["prediction"],
            full_trace, trajectory["score"]
        )
        
        # Create ONE reflective example from ONE span
        predictor_examples.append({
            "Inputs": processed_inputs,
            "Generated Outputs": processed_outputs,
            "Feedback": feedback
        })
    
    # Store ≤N examples for this predictor
    reflective_dataset[predictor_name] = predictor_examples

return reflective_dataset
```

**Result**: ≤N examples per predictor (P × ≤N total examples)

### Span Selection Logic (lines 189-198)

1. **Priority: Failed spans** - If ANY span is `FailedPrediction`, select it
2. **Skip logic** - If no failed span but module output failed, skip trajectory
3. **Random selection** - Otherwise, randomly pick one span (uses reproducible RNG)

**Rationale**: Prevents over-representing examples where predictor is called multiple times. Maintains balanced minibatch.

### Input/Output Processing

**Inputs** (lines 200-229):
- **History objects**: Formatted as numbered JSON under "Context" key
- **Type objects** (e.g., `dspy.Image`): Preserved if using custom proposer
- **Regular inputs**: Stringified via `str()`

**Outputs** (lines 231-239):
- **Failed predictions**: Raw completion text with error message
- **Successful predictions**: All fields stringified

### Feedback Generation (lines 241-263)

**For format failures**:
- Uses `ChatAdapter` to show expected structure
- Feedback: "Your output failed to parse. Follow this structure: ..."

**For regular predictions**:
- Calls predictor's feedback function from feedback map
- Passes: `pred_name`, single-span trace, full trace, module I/O
- Validates score consistency (warns on mismatch)

## Optimization Flow

1. **Evaluation**: GEPA samples minibatch (size=`reflection_minibatch_size`, default 3), evaluates with trace capture
2. **Reflection**: Component selector chooses predictors to optimize, adapter builds reflective dataset
3. **Proposal**: Reflection LM or custom proposer analyzes reflective dataset, generates new instructions
4. **Evolution**: New instructions evaluated on validation set, added to population if improved

## Example

**Simple pipeline** (`query_rewriter → answer_generator`):

Minibatch of 3 examples:
- Example 1: `query_rewriter` failed to parse
- Example 2: `query_rewriter` succeeded, `answer_generator` incomplete
- Example 3: Perfect

Reflective dataset for `query_rewriter`:
```python
{
    "query_rewriter": [
        {  # From trajectory 1
            "Inputs": {"question": "What is the capital of France?"},
            "Generated Outputs": "Couldn't parse...",
            "Feedback": "Your output failed to parse. Follow this structure: ..."
        },
        {  # From trajectory 2
            "Inputs": {"question": "Who invented the telephone?"},
            "Generated Outputs": {"rewritten_query": "telephone inventor"},
            "Feedback": "Too brief, loses context about 'who'. Score: 0.5"
        },
        {  # From trajectory 3
            "Inputs": {"question": "What year did WWII end?"},
            "Generated Outputs": {"rewritten_query": "World War II end date year"},
            "Feedback": "Good rewrite. Score: 1.0"
        }
    ]
}
```

Result: 3 spans (one per trajectory) → 3 reflective examples

## Key Design Decisions

**Predictor-level granularity**: Optimizes individual predictors, not just the entire module. Enables targeted improvements.

**Span-based learning**: Selects ONE span per trajectory to prevent over-representation. If predictor called 10x in trajectory, still only 1 example.

**Trace-based feedback**: Metrics receive full trace (all spans) for context, but generate feedback about specific span.

**Priority to failures**: Failed spans selected first. Ensures GEPA learns from critical errors.

**Reproducible selection**: Random selection uses seeded RNG for deterministic optimization.

**Module-level scoring**: Currently only module-level scores used (predictor-level scoring coming soon).

## Limitations

1. **Single-span feedback**: For agentic/iterative systems (ReAct with 10+ thought→action loops), one span may be insufficient. Consider custom adapters that analyze full trajectories.

2. **Module-level scoring only**: Predictor-specific scores ignored (support planned).

3. **Score determinism**: Metric should return same module-level score with/without `pred_name` (warns on mismatch).

## Adapter Interface

`DspyAdapter` implements `GEPAAdapter` protocol:
- `build_program(candidate)`: Constructs DSPy module from instruction dict
- `evaluate(batch, candidate, capture_traces)`: Evaluates with optional trace capture
- `make_reflective_dataset(...)`: Builds reflective dataset (detailed above)
- `propose_new_texts(...)`: (Optional) Custom instruction proposal

## Conclusion

DSPy-GEPA uses span-based learning to evolve prompts:
1. Capture full traces (all predictor invocations)
2. Select ONE span per trajectory per predictor
3. Generate feedback about each span
4. Propose improved instructions via reflection

**Design benefits**:
- Balanced representation (≤N examples per predictor)
- Predictor-level granularity
- Context-aware feedback (both span and trace context)
- Scalability (prevents dataset explosion)

**When to use**: Simple pipelines where each predictor called once/few times per example.

**When to customize**: Agentic systems where analyzing full trajectories is critical (see your `DspyFullTraceInstructionAdapter`).
