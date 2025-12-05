"""
Build demos manually in low data environment.
Test w/
python -m exo.utils.dspy_utils.demos

main function is `load_mlflow_traces_to_examples`
"""

import json
import os
from pathlib import Path
from typing import List, Optional, Dict, Any, cast
import dspy
from rich import print
from mlflow.entities import Trace


TEST_MODULE_TYPES = [
        "task_agent_reflection",
        "task_agent_action",
        "task_agent_review",
        "web_search_agent_reflection",
        "web_search_agent_action",
        "wiki_agent_reflection",
        "wiki_agent_action",
        
    ]

def _extract_example_from_mlflow_trace(trace: Trace) -> Optional[dspy.Example]:
    """
    Extract a dspy.Example from an MLflow trace object.
    
    Args:
        trace: MLflow trace object
        
    Returns:
        dspy.Example object or None if extraction fails
        
    Note: This handles the direct MLflow trace structure which may differ 
    from the exported JSON file structure.
    """
    try:
        # Check if trace has data and spans
        if not hasattr(trace, 'data') or not trace.data or not hasattr(trace.data, 'spans'):
            print(f"Warning: MLflow trace {trace.info.request_id} has no spans, skipping")
            return None
        
        # Find the first LLM span
        llm_span = None
        for span in trace.data.spans:
            span_type = getattr(span, 'span_type', 'UNKNOWN')
            if span_type == "LLM":
                llm_span = span
                break
        
        if llm_span is None:
            print(f"Warning: No LLM span found in MLflow trace {trace.info.request_id}, skipping")
            return None
        
        # Extract inputs and outputs
        inputs = getattr(llm_span, 'inputs', {}) or {}
        outputs = getattr(llm_span, 'outputs', {}) or {}
        
        if not inputs and not outputs:
            print(f"Warning: No inputs or outputs in LLM span of MLflow trace {trace.info.request_id}, skipping")
            return None
        
        # Create dspy.Example from inputs and outputs
        example_data = {}
        example_data.update(inputs)
        example_data.update(outputs)
        
        # Create the Example object
        example = dspy.Example(**example_data)
        
        # Mark input fields based on what was in the inputs dict
        input_keys = list(inputs.keys())
        if input_keys:
            example = example.with_inputs(*input_keys)
        
        return example
        
    except Exception as e:
        print(f"Error extracting example from MLflow trace: {e}")
        return None


def _get_mlflow_traces(module_type: str, max_traces: int = 10) -> List[dspy.Example]:
    """
    Query MLflow for traces matching module_type and approved_for_training=true.
    
    Args:
        module_type: The module type to search for
        max_traces: Maximum number of traces to retrieve
        
    Returns:
        List of dspy.Example objects from MLflow traces
    """
    try:
        # Import MLflow here to avoid dependency issues if not available
        import mlflow
        from mlflow.entities import Run
        from mlflow.tracking import MlflowClient
        from mlflow.exceptions import MlflowException
        
        # Setup MLflow client
        client = MlflowClient()
        
        # Get all experiments
        experiments = client.search_experiments()
        experiment_ids = [str(exp.experiment_id) for exp in experiments if exp.experiment_id is not None]
        
        if not experiment_ids:
            print("Warning: No experiments found in MLflow")
            return []
        
        all_traces = []
        # trace count for each task id
        task_id_counts = {}

        # search for runs that are wholesale approved for training
        runs = mlflow.search_runs(
            filter_string='tags.approved_for_training = "true"',
            experiment_ids=experiment_ids,
            output_format='list',
        )
        runs = cast(List[Run], runs)
        print(f"Found {len(runs)} runs approved for training")

        for run in runs:
            run_traces = mlflow.search_traces(
                filter_string=f"tags.module_type = '{module_type}'",
                run_id=run.info.run_id,
                experiment_ids=experiment_ids,
                return_type='list',
            )
            if len(run_traces) > 0:
                task_id = run.data.tags.get('task_id')
                if task_id:
                    task_id_counts[task_id] = task_id_counts.get(task_id, 0) + len(run_traces)
                else:
                    print(f"[red]Warning:[/red] No task_id found for run {run.info.run_id}")

            run_traces = cast(List[Trace], run_traces)
            all_traces.extend(run_traces)
            print(f"Found {len(run_traces)} traces for approved run {run.info.run_id}")
        
        # Search for traces with matching module_type and approved_for_training=true
        filter_string = f"tags.module_type = '{module_type}' AND tags.approved_for_training = 'true'"
        print(f"Searching MLflow for traces with filter: {filter_string}")
        
        individual_traces = client.search_traces(
            experiment_ids=experiment_ids,
            filter_string=filter_string,
            max_results=max_traces
        )
        if individual_traces:
            for trace in individual_traces:
                run_id = trace.info.request_metadata.get('mlflow.sourceRun')
                if run_id:
                    run = client.get_run(run_id)
                    task_id = run.data.tags.get('task_id')
                    if task_id:
                        task_id_counts[task_id] = task_id_counts.get(task_id, 0) + 1
                    else:
                        print(f"[red]Warning:[/red] No task_id found for run {run.info.run_id}")
                else:
                    print(f"[red]Warning:[/red] No run_id found for trace {trace.info.request_id}")

        all_traces.extend(individual_traces)
        print(f"Found {len(individual_traces)} additional individual traces approved for training")
        
        # Deduplicate by request_id
        seen_request_ids = set()
        unique_traces = []

        for trace in all_traces:
            if trace.info.request_id not in seen_request_ids:
                seen_request_ids.add(trace.info.request_id)
                unique_traces.append(trace)
            else:
                print(f"[red]Warning:[/red] Skipping duplicate trace {trace.info.request_id}")

        # Respect max_traces limit after deduplication
        if len(unique_traces) > max_traces:
            unique_traces = unique_traces[:max_traces]
            print(f"Limited to {max_traces} traces as requested")

        print(f"Found {len(unique_traces)} total unique MLflow traces matching criteria")
        print(f"Task ID counts: {task_id_counts}")
        
        examples = []
        for trace in unique_traces:
            example = _extract_example_from_mlflow_trace(trace)
            if example is not None:
                examples.append(example)
        
        print(f"Successfully extracted {len(examples)} examples from MLflow traces")
        return examples
        
    except ImportError:
        print("Warning: MLflow not available, skipping MLflow trace search")
        return []
    except Exception as e:
        print(f"Error querying MLflow traces: {e}")
        return []
    
def _get_fixed_traces(module_type: str, num_demos: int) -> List[dspy.Example]:
    examples = []
    # PRIMARY: Load from examples directory (existing functionality)
    trace_dir = Path("examples/requests") / module_type
    
    if trace_dir.exists() and trace_dir.is_dir():
        json_files = list(trace_dir.glob("*.json"))
        
        if json_files:
            print(f"Loading primary examples from {trace_dir}")
            
            for json_file in json_files:
                try:
                    # Load the JSON trace
                    with open(json_file, 'r', encoding='utf-8') as f:
                        trace_data = json.load(f)
                    
                    # Verify it has spans
                    if "spans" not in trace_data or not trace_data["spans"]:
                        print(f"Warning: No spans found in {json_file}, skipping")
                        continue
                    
                    # Get the first span
                    first_span = trace_data["spans"][0]
                    
                    # Verify span has required attributes
                    if "attributes" not in first_span:
                        print(f"Warning: No attributes found in first span of {json_file}, skipping")
                        continue
                    
                    attributes = first_span["attributes"]
                    
                    # Verify spanType is "LLM"
                    if attributes.get("mlflow.spanType") != "LLM":
                        print(f"Warning: First span is not LLM type in {json_file}, skipping")
                        continue
                    
                    # Verify span has inputs and outputs
                    if "inputs" not in first_span or "outputs" not in first_span:
                        print(f"Warning: Missing inputs or outputs in first span of {json_file}, skipping")
                        continue
                    
                    inputs = first_span["inputs"]
                    outputs = first_span["outputs"]
                    
                    # Create dspy.Example from inputs and outputs
                    # Combine inputs and outputs into a single dict for the Example
                    example_data = {}
                    example_data.update(inputs)
                    example_data.update(outputs)
                    
                    # Create the Example object
                    example = dspy.Example(**example_data)
                    
                    # Mark input fields based on what was in the inputs dict
                    input_keys = list(inputs.keys())
                    if input_keys:
                        example = example.with_inputs(*input_keys)
                    
                    examples.append(example)
                    
                    # Check if we've reached the limit
                    if num_demos is not None and len(examples) >= num_demos:
                        print(f"Reached num_demos limit of {num_demos} with primary examples")
                        break
                    
                except json.JSONDecodeError as e:
                    print(f"Error parsing JSON file {json_file}: {e}")
                    continue
                except Exception as e:
                    print(f"Error processing file {json_file}: {e}")
                    continue
        else:
            print(f"No JSON files found in {trace_dir}")
    else:
        print(f"Directory not found: {trace_dir}")

    return examples


def load_mlflow_traces_to_examples(module_type: str, num_demos: int) -> List[dspy.Example]:
    """
    Load mlflow traces from examples/requests/{module_type} directory and MLflow database,
    converting them to dspy.Example objects.
    
    Priority order:
    1. First: Load from examples/requests/{module_type}/ JSON files (primary source)
    2. Second: Query MLflow for traces with matching module_type and approved_for_training=true (secondary source)
    
    Args:
        module_type: String identifier for the module type (e.g., "task_agent_action")
        num_demos: Optional limit on total number of examples to return
        
    Returns:
        List[dspy.Example]: List of dspy.Example objects created from traces
            
    Note: Structural differences between file-based and MLflow traces:
    - File-based traces: Flattened JSON structure with trace-level metadata
    - MLflow traces: Direct trace objects with nested span structure
    - Both should have the same span.inputs and span.outputs structure for LLM spans
    """
    # PRIMARY: Load from examples directory (existing functionality)
    examples = _get_fixed_traces(module_type=module_type, num_demos=num_demos)
    primary_count = len(examples)
    print(f"Loaded {primary_count} (fixed) examples from primary source (files)")
    
    # SECONDARY: Query MLflow if we need more examples
    remaining_demos = None
    if num_demos is not None:
        remaining_demos = max(0, num_demos - len(examples))
    
    if remaining_demos is None or remaining_demos > 0:
        print("Querying MLflow for additional examples...")
        max_mlflow_traces = remaining_demos if remaining_demos is not None else 100
        
        mlflow_examples = _get_mlflow_traces(module_type, max_mlflow_traces)
        
        # Add MLflow examples up to the limit
        for example in mlflow_examples:
            examples.append(example)
            if num_demos is not None and len(examples) >= num_demos:
                break
        
        secondary_count = len(examples) - primary_count
        print(f"Added {secondary_count} examples from secondary source (MLflow)")
        
    total_count = len(examples)
    print(f"Successfully loaded {total_count} total examples ({primary_count} primary + {total_count - primary_count} secondary)")
    
    return examples


if __name__ == "__main__":
    """
    Simple test script to check the function with different module types.
    """
    
    for module_type in TEST_MODULE_TYPES:
        print(f"\n=== Testing module_type: {module_type} ===")
        try:            
            examples = load_mlflow_traces_to_examples(module_type, num_demos=8)
            print(f"Loaded {len(examples)} examples (limit=8)")
            
            # Show details of first example if available
            if examples:
                first_example = examples[0]
                input_keys = set(first_example.inputs().keys())
                output_keys = set(first_example.labels().keys())
                
                print(f"First example total fields: {len(first_example.keys())}")
                print(f"Input fields: {len(input_keys)} - {list(input_keys)}")
                print(f"Output fields: {len(output_keys)} - {list(output_keys)}")
                print(f"Sample content (first 200 chars): {str(first_example)[:200]}...")

                for example in examples:
                    if set(example.inputs().keys()) != input_keys:
                        raise ValueError(f"Input keys mismatch for example {str(example)[:100]}. Expected {input_keys}, got {example.inputs().keys()}")
                    if set(example.labels().keys()) != output_keys:
                        raise ValueError(f"Output keys mismatch for example {str(example)[:100]}. Expected {output_keys}, got {example.labels().keys()}")
                    # print(example)

                
        except Exception as e:
            print(f"[red]Error loading {module_type}: {e}[/red]")
    
    print("\n=== Test completed ===")

