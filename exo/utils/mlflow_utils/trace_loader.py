"""
MLflow utilities for loading and processing traces.
"""

import gc
import json
import logging
import os
import re
from typing import List, Dict, Any, Optional, cast, Callable, Union, Set
from datetime import datetime, timezone
import mlflow
from mlflow.tracking import MlflowClient
from mlflow.entities import Trace, Run
from exo.constants.mlflow import TASK_ID_KEY

logger = logging.getLogger(__name__)

# Configure MLflow client to fail fast instead of hanging on retries
# This allows us to catch errors quickly and get detailed error information
os.environ.setdefault('MLFLOW_HTTP_REQUEST_MAX_RETRIES', '3')
os.environ.setdefault('MLFLOW_HTTP_REQUEST_TIMEOUT', '10')

client = MlflowClient()


def get_experiment_id_by_name(experiment_name: str) -> Optional[str]:
    """
    Get experiment ID by name.
    
    Args:
        experiment_name: Name of the MLflow experiment.
        
    Returns:
        Experiment ID if found, None otherwise.
    """
    try:
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment:
            return experiment.experiment_id
        else:
            logger.warning(f"Experiment '{experiment_name}' not found")
            return None
    except Exception as e:
        logger.error(f"Error getting experiment by name: {e}")
        return None


def _search_and_extract_traces(
    experiment_name: str,
    max_results: int,
    filter_parts: List[str],
    extract_fn: Callable[[Trace], Optional[Dict[str, Any]]],
    description: str,
    start_timestamp_ms: Optional[int] = None,
    include_spans: bool = False,
    run_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Generic function to search traces and extract data.
    
    Args:
        experiment_name: Name of the MLflow experiment.
        max_results: Maximum number of traces to retrieve.
        filter_parts: List of filter string parts to combine with AND.
        extract_fn: Function to extract data from each trace.
        description: Description for logging (e.g., "task_id-based", "format_final_answer").
        start_timestamp_ms: Optional timestamp in milliseconds for filtering.
        include_spans: Whether to include span data.
        run_id: Optional run ID to filter traces by specific run.
        
    Returns:
        List of extracted trace data dictionaries.
    """
    try:
        experiment_id = get_experiment_id_by_name(experiment_name)
        if not experiment_id:
            logger.warning(f"Cannot load traces: experiment '{experiment_name}' not found")
            return []
        
        # Build filter string with timestamp if provided
        # Create a copy to avoid modifying the original list
        filter_parts_with_timestamp = filter_parts.copy()
        if start_timestamp_ms is not None:
            filter_parts_with_timestamp.append(f"timestamp >= {start_timestamp_ms}")
        filter_string = " AND ".join(filter_parts_with_timestamp) if filter_parts_with_timestamp else None
        
        logger.info(f"Loading up to {max_results} {description} traces from experiment '{experiment_name}'...")
        if filter_string:
            logger.info(f"Using filter: {filter_string}")
        if start_timestamp_ms:
            start_dt = datetime.fromtimestamp(start_timestamp_ms / 1000, tz=timezone.utc)
            logger.info(f"Filtering traces from {start_dt.isoformat()} onwards")
        
        # Search for traces
        traces = mlflow.search_traces(
            experiment_ids=[experiment_id],
            run_id=run_id,
            filter_string=filter_string,
            max_results=max_results,
            order_by=["timestamp DESC"],
            return_type='list',
            include_spans=include_spans,
        )
        logger.info(f"Found {len(traces)} traces")
        traces = cast(List[Trace], traces)
        
        if len(traces) == 0:
            logger.warning("No traces found")
            return []
        logger.info(f"Found {len(traces)} traces, extracting data...")
        
        # Extract data immediately and discard full trace objects
        all_extracted_data = []
        for i, trace in enumerate(traces):
            if i % 100 == 0 and i > 0:
                logger.info(f"Processed {i}/{len(traces)} traces...")
            
            data = extract_fn(trace)
            if data:
                all_extracted_data.append(data)
        
        logger.info(f"Extracted data from {len(all_extracted_data)} traces")
        return all_extracted_data
        
    except Exception as e:
        logger.error(f"Error retrieving {description} traces from experiment '{experiment_name}': {e}")
        return []


def get_trace_data_by_experiment(
    experiment_name: str, 
    max_results: int,
    include_spans: bool,
    start_timestamp_ms: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Get trace data from an experiment, extracting only task_id and answer to save memory.
    
    Args:
        experiment_name: Name of the MLflow experiment.
        max_results: Maximum number of traces to retrieve.
        include_spans: Whether to include span data. Set to False to reduce HTTP requests
            and memory usage. When False, uses trace.info.trace_metadata for extraction.
        start_timestamp_ms: Optional timestamp in milliseconds. Only traces created after
            this timestamp will be retrieved.
        
    Returns:
        List of extracted trace data dictionaries containing task_id, answer, and trace_id.
    """
    filter_parts = [f"tags.{TASK_ID_KEY} != ''"]
    return _search_and_extract_traces(
        experiment_name=experiment_name,
        max_results=max_results,
        filter_parts=filter_parts,
        extract_fn=extract_trace_metadata_outputs,
        description="task_id-based",
        start_timestamp_ms=start_timestamp_ms,
        include_spans=include_spans,
    )


def _parse_trace_metadata_json(
    trace: Trace,
    metadata_key: str,
) -> Optional[Dict[str, Any]]:
    """
    Parse JSON from trace metadata.
    
    Args:
        trace: MLflow Trace object.
        metadata_key: Key in trace.info.trace_metadata (e.g., 'mlflow.traceOutputs', 'mlflow.traceInputs').
        
    Returns:
        Parsed JSON as dictionary, or None if parsing fails.
    """
    metadata_json = trace.info.trace_metadata.get(metadata_key)
    if not metadata_json:
        logger.warning(f"Trace {trace.info.request_id} has no {metadata_key} metadata")
        return None
    
    try:
        return json.loads(metadata_json)
    except json.JSONDecodeError as e:
        logger.debug(f"Failed to parse {metadata_key} JSON for trace {trace.info.request_id}: {e}")
        return None


def extract_trace_metadata_outputs(trace: Trace) -> Optional[Dict[str, Any]]:
    """
    Extract answer and task_id from trace metadata (not spans).
    
    Uses trace.info.trace_metadata['mlflow.traceOutputs'] which contains the top-level
    outputs without needing to load span data. This is more efficient when include_spans=False.
    
    Args:
        trace: MLflow Trace object.
        
    Returns:
        Dictionary with task_id and answer, or None if no answer found or extraction fails.
    """
    try:
        # Extract task_id from tags
        task_id = trace.info.tags.get(TASK_ID_KEY)
        if not task_id:
            logger.warning(f"Trace {trace.info.request_id} has no task_id tag")
            return None
        
        # Parse trace outputs
        trace_outputs = _parse_trace_metadata_json(trace, 'mlflow.traceOutputs')
        if not trace_outputs:
            return None
        
        # Get answer from parsed outputs
        answer = trace_outputs.get('answer')
        if answer is None:
            logger.debug(f"Trace {trace.info.request_id} for task {task_id} has no answer in outputs")
            return None
        
        return {
            'task_id': task_id,
            'answer': answer,
            'trace_id': trace.info.request_id,
        }
        
    except Exception as e:
        logger.error(f"Error extracting data from trace: {e}")
        return None


def _parse_prediction_string(prediction_str: str) -> tuple[Optional[str], Optional[str]]:
    """
    Parse Prediction string representation to extract answer and error.
    
    Handles format: "Prediction(\\n answer='96.8',\\n error=None\\n)"
    
    Args:
        prediction_str: String representation of a Prediction object.
        
    Returns:
        Tuple of (answer, error) where both can be None.
    """
    answer = None
    error = None
    
    # Extract answer (handles both single and double quotes)
    answer_match = re.search(r'answer=(["\'])((\\.|(?!\1).)*?)\1', prediction_str, re.DOTALL)
    if answer_match:
        answer = answer_match.group(2)
    
    # Extract error (handles both single and double quotes, or None)
    error_match = re.search(r'error=(["\'])((\\.|(?!\1).)*?)\1', prediction_str, re.DOTALL)
    if error_match:
        error = error_match.group(2)
    elif 'error=None' in prediction_str:
        error = None
    
    return answer, error


def _extract_answer_and_error_from_outputs(outputs: Any) -> tuple[Optional[str], Optional[str]]:
    """
    Extract answer and error from trace outputs.
    
    Handles multiple output formats:
    - Dict: {'answer': '96.8', 'error': None}
    - List with Prediction string: ["Prediction(\\n answer='96.8',\\n error=None\\n)"]
    - Direct Prediction string: "Prediction(\\n answer='96.8',\\n error=None\\n)"
    
    Args:
        outputs: Trace outputs in any supported format.
        
    Returns:
        Tuple of (answer, error) where both can be None.
    """
    answer = None
    error = None
    
    # Handle dict format (parsed Prediction)
    if isinstance(outputs, dict):
        answer = outputs.get('answer')
        error = outputs.get('error')
    # Handle list format (string representation of Prediction)
    elif isinstance(outputs, list) and len(outputs) > 0:
        prediction_str = outputs[0]
        if isinstance(prediction_str, str) and prediction_str.startswith('Prediction('):
            answer, error = _parse_prediction_string(prediction_str)
    # Handle direct string format
    elif isinstance(outputs, str) and outputs.startswith('Prediction('):
        answer, error = _parse_prediction_string(outputs)
    
    return answer, error


def extract_all_task_results_for_eval(trace: Trace) -> Optional[Dict[str, Any]]:
    """
    Extract task_id, answer, error, task_status, level, timestamp from trace metadata.
    
    Extended version of extract_trace_metadata_outputs that also extracts error information
    and other metadata needed for evaluation scoring. For large traces where metadata JSON
    is truncated, fetches the individual trace with spans to get complete data.
    
    Handles both dict format (e.g., {'answer': '96.8', 'error': None}) and string format
    (e.g., "Prediction(\\n answer='96.8',\\n error=None\\n)").
    
    Args:
        trace: MLflow Trace object.
        
    Returns:
        Dictionary with task_id, answer (or None), error (or None), task_status, level (or None),
        timestamp, and trace_id. Returns None if task_id is missing.
    """
    try:
        # Extract task_id from tags
        task_id = trace.info.tags.get(TASK_ID_KEY)
        if not task_id:
            logger.debug(f"Trace {trace.info.request_id} has no task_id tag")
            return None
        
        # Extract task_status from tags
        task_status = trace.info.tags.get("task_status", "")
        
        # Extract level from tags if available
        level_str = trace.info.tags.get("level")
        level = int(level_str) if level_str else None
        
        # Get timestamp
        timestamp_ms = trace.info.timestamp_ms if hasattr(trace.info, 'timestamp_ms') else None
        
        # Get outputs (from metadata or by fetching with spans)
        trace_outputs = _parse_trace_metadata_json(trace, 'mlflow.traceOutputs')
        
        if not trace_outputs:
            # Metadata truncated - fetch this specific trace with spans to get complete data
            # logger.info(f"Trace {trace.info.request_id} (task {task_id}) has truncated metadata, fetching with spans...")
            trace_with_spans = client.get_trace(trace.info.request_id)
            root_span = trace_with_spans.data.spans[0]
            trace_outputs = root_span.outputs
            
            # Clean up to save memory
            del trace_with_spans
            del root_span
            gc.collect()

        if not trace_outputs:
            logger.error(f"Trace {trace.info.request_id} (task {task_id}) has no outputs")
        
        # Extract answer and error from outputs (handles all formats)
        answer, error = _extract_answer_and_error_from_outputs(trace_outputs)
        
        # Return result even if answer/error are None (for failed tasks)
        return {
            'task_id': task_id,
            'answer': answer,
            'error': error,
            'task_status': task_status,
            'level': level,
            'timestamp': timestamp_ms,
            'trace_id': trace.info.request_id,
        }
        
    except Exception as e:
        logger.error(f"Error extracting task results from trace: {e}")
        return None


def group_traces_by_task_id(trace_data_list: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Group trace data by task_id.
    
    Args:
        trace_data_list: List of trace data dictionaries (from extract_trace_data).
        
    Returns:
        Dictionary mapping task_id to list of trace data dictionaries.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    
    for trace_data in trace_data_list:
        task_id = trace_data.get('task_id')
        if task_id:
            if task_id not in grouped:
                grouped[task_id] = []
            grouped[task_id].append(trace_data)
    
    logger.info(f"Grouped traces into {len(grouped)} unique task_ids")
    return grouped


def get_trace_data_for_final_answer_format(
    experiment_name: str,
    max_results: int,
    start_timestamp_ms: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Get trace data for format_final_answer optimization experiments.
    
    Filters traces by run tags: kind='optimize' and module='format_final_answer'.
    Extracts question from inputs and answer from outputs.
    
    Note: Since tags are on runs (not traces), we search runs first, then get traces.
    Note: Uses include_spans=True to get full Prediction outputs (metadata is truncated).
    
    Args:
        experiment_name: Name of the MLflow experiment.
        max_results: Maximum number of traces to retrieve.
        start_timestamp_ms: Optional timestamp in milliseconds. Only traces created after
            this timestamp will be retrieved.
        
    Returns:
        List of extracted trace data dictionaries containing question, answer, and trace_id.
    """
    try:
        experiment_id = get_experiment_id_by_name(experiment_name)
        if not experiment_id:
            logger.warning(f"Cannot load traces: experiment '{experiment_name}' not found")
            return []
        
        # Search for runs with the optimization tags
        logger.info(f"Searching for optimization runs in experiment '{experiment_name}'...")
        runs = mlflow.search_runs(
            experiment_ids=[experiment_id],
            filter_string="tags.kind = 'optimize' AND tags.module = 'format_final_answer'",
            output_format='list',
        )
        runs = cast(List[Run], runs)
        
        if len(runs) == 0:
            logger.warning("No optimization runs found")
            return []
        
        logger.info(f"Found {len(runs)} optimization runs, searching for traces...")
        
        # Collect traces from all matching runs
        all_trace_data = []
        for run in runs:
            # Get traces for this run using the shared function
            # Use include_spans=True to get full Prediction outputs
            run_traces = _search_and_extract_traces(
                experiment_name=experiment_name,
                max_results=max_results,
                filter_parts=[],  # No additional filters needed
                extract_fn=extract_format_final_answer_data,
                description="format_final_answer",
                start_timestamp_ms=start_timestamp_ms,
                include_spans=True,  # Need spans to get full Prediction outputs
                run_id=run.info.run_id,
            )
            
            all_trace_data.extend(run_traces)
            
            # Stop if we've collected enough traces
            if len(all_trace_data) >= max_results:
                all_trace_data = all_trace_data[:max_results]
                break
        
        logger.info(f"Total extracted data from {len(all_trace_data)} traces across all runs")
        return all_trace_data
        
    except Exception as e:
        logger.error(f"Error retrieving format_final_answer traces from experiment '{experiment_name}': {e}")
        return []


def extract_format_final_answer_data(trace: Trace) -> Optional[Dict[str, Any]]:
    """
    Extract question and answer from format_final_answer trace spans.

    Uses spans to get full Prediction outputs (metadata is truncated for large outputs).

    Args:
        trace: MLflow Trace object with spans.

    Returns:
        Dictionary with question and answer, or None if extraction fails.
    """
    try:
        if not trace.data or not trace.data.spans:
            logger.warning(f"Trace {trace.info.request_id} has no span data")
            return None

        # Get the root span (should be the FormatFinalAnswerModule call)
        root_span = trace.data.spans[0]

        # Extract question from inputs
        inputs = root_span.inputs
        if not inputs:
            logger.debug(f"Trace {trace.info.request_id} has no inputs")
            return None

        question = inputs.get('question')
        if not question:
            logger.debug(f"Trace {trace.info.request_id} has no question in inputs")
            return None

        # Extract answer from outputs (DSPy Prediction object)
        # Outputs can be either:
        # 1. A dict with 'formatted_answer' key (parsed format)
        # 2. A list where first element is string representation of Prediction
        outputs = root_span.outputs
        if not outputs:
            logger.debug(f"Trace {trace.info.request_id} has no outputs")
            return None

        # Handle dict format (parsed Prediction)
        if isinstance(outputs, dict):
            answer = outputs.get('formatted_answer')
            if not answer:
                logger.warning(f"Trace {trace.info.request_id} has dict outputs but no 'formatted_answer' key")
                return None
        # Handle list format (string representation of Prediction)
        elif isinstance(outputs, list) and len(outputs) > 0:
            # Parse the Prediction string to extract formatted_answer
            # Format: "Prediction(\n    reasoning='...', \n    formatted_answer='...'\n)"
            prediction_str = outputs[0]
            if not isinstance(prediction_str, str):
                logger.warning(f"Trace {trace.info.request_id} has unexpected output format in list")
                return None

            # Parse the Prediction string to extract formatted_answer
            # Pattern handles both single and double quotes using backreference
            # Also handles escaped characters (like \' or \") within the answer
            # (\\.|(?!\1).)* means: match either an escaped char (\\.) OR any char that's not the quote
            match = re.search(r'formatted_answer=(["\'])((\\.|(?!\1).)*?)\1', prediction_str, re.DOTALL)
            if not match:
                # Log the question and prediction string for debugging
                question_preview = question[:50] + "..." if len(question) > 50 else question
                prediction_preview = prediction_str[:200] + "..." if len(prediction_str) > 200 else prediction_str
                logger.warning(f"Trace {trace.info.request_id} for question '{question_preview}' has no formatted_answer in prediction. Prediction string: {prediction_preview}")
                return None

            answer = match.group(2)
        else:
            logger.warning(f"Trace {trace.info.request_id} has unexpected outputs type: {type(outputs)}")
            return None

        return {
            'question': question,
            'answer': answer,
            'trace_id': trace.info.request_id,
        }

    except Exception as e:
        logger.error(f"Error extracting format_final_answer data from trace: {e}")
        return None


def _extract_full_trace_reflection_output_from_trace_with_spans(trace: Trace) -> Optional[Dict[str, Any]]:
    """
    Extract outputs from FullTraceComponentSelector ChainOfThought.forward spans.

    Searches for spans with name 'ChainOfThought.forward' that have 'task_trace' in inputs,
    then extracts the reflection outputs (predictor_name, feedback, estimated_impact).

    Args:
        trace: MLflow Trace object with spans loaded.

    Returns:
        Dictionary with trace_id, timestamp, predictor_name, feedback, and estimated_impact,
        or None if extraction fails.
    """
    try:
        if not trace.data or not trace.data.spans:
            return None

        # Find span with name 'ChainOfThought.forward' and 'task_trace' in inputs
        target_span = None
        for span in trace.data.spans:
            if span.name == 'ChainOfThought.forward':
                inputs = span.inputs
                if inputs and 'task_trace' in inputs:
                    target_span = span
                    break

        if target_span is None:
            return None

        # Extract outputs
        outputs = target_span.outputs
        if not outputs:
            return None

        # Handle dict format (parsed Prediction)
        predictor_name = None
        feedback = None
        estimated_impact = None

        if isinstance(outputs, dict):
            predictor_name = outputs.get('predictor_name')
            feedback = outputs.get('feedback')
            estimated_impact = outputs.get('estimated_impact')
        # Handle list format (string representation of Prediction)
        elif isinstance(outputs, list) and len(outputs) > 0:
            prediction_str = outputs[0]
            if not isinstance(prediction_str, str):
                return None

            # Parse the Prediction string to extract fields
            predictor_match = re.search(r"predictor_name=([\"'])((\\.|(?!\1).)*?)\1", prediction_str, re.DOTALL)
            feedback_match = re.search(r"feedback=([\"'])((\\.|(?!\1).)*?)\1", prediction_str, re.DOTALL)
            impact_match = re.search(r"estimated_impact=([\d.]+)", prediction_str)

            if predictor_match:
                predictor_name = predictor_match.group(2)
            if feedback_match:
                feedback = feedback_match.group(2)
            if impact_match:
                try:
                    estimated_impact = float(impact_match.group(1))
                except ValueError:
                    return None
        else:
            return None

        if predictor_name is None or feedback is None or estimated_impact is None:
            return None

        # Get timestamp
        timestamp_ms = trace.info.timestamp_ms if hasattr(trace.info, 'timestamp_ms') else None

        return {
            'trace_id': trace.info.request_id,
            'timestamp': timestamp_ms,
            'predictor_name': predictor_name,
            'feedback': feedback,
            'estimated_impact': estimated_impact,
        }

    except Exception as e:
        logger.error(f"Error extracting full trace reflection output from trace: {e}")
        return None


def get_full_trace_reflection_traces(
    experiment_name: str,
    max_results: int = 10000,
    start_timestamp_ms: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Get all traces generated by FullTraceComponentSelector.

    Uses a two-phase approach to avoid OOM:
    1. Query with include_spans=False to get trace IDs filtered by name
    2. Fetch individual traces one-by-one with client.get_trace()
    
    Filters for traces with name 'ChainOfThought.forward' (DSPy ChainOfThought traces),
    then checks each trace for task_trace inputs to identify FullTraceComponentSelector traces.

    Args:
        experiment_name: Name of the MLflow experiment.
        max_results: Maximum number of traces to retrieve.
        start_timestamp_ms: Optional timestamp in milliseconds. Only traces created after
            this timestamp will be retrieved.

    Returns:
        List of dictionaries containing trace_id, timestamp, predictor_name, feedback,
        and estimated_impact.
        
    References:
        MLflow trace search syntax: https://mlflow.org/docs/latest/genai/tracing/search-traces/
    """
    try:
        experiment_id = get_experiment_id_by_name(experiment_name)
        if not experiment_id:
            logger.warning(f"Cannot load traces: experiment '{experiment_name}' not found")
            return []
        
        # Build filter for timestamp
        filter_parts = []
        if start_timestamp_ms is not None:
            filter_parts.append(f"timestamp >= {start_timestamp_ms}")
        
        # Filter by trace name to narrow search
        filter_parts.append("trace.name = 'ChainOfThought.forward'")
        filter_string = " AND ".join(filter_parts) if filter_parts else None
        
        logger.info(f"Loading up to {max_results} full trace reflection traces from experiment '{experiment_name}'...")
        if filter_string:
            logger.info(f"Using filter: {filter_string}")
        
        # Phase 1: Get trace IDs without loading span data
        traces = mlflow.search_traces(
            experiment_ids=[experiment_id],
            filter_string=filter_string,
            max_results=max_results,
            order_by=["timestamp DESC"],
            return_type='list',
            include_spans=False,  # Don't load spans yet - avoids OOM
        )
        traces = cast(List[Trace], traces)
        
        logger.info(f"Found {len(traces)} ChainOfThought.forward traces, fetching span data...")
        
        if len(traces) == 0:
            logger.warning("No traces found")
            return []
        
        # Phase 2: Fetch individual traces with spans and extract data
        all_extracted_data = []
        for i, trace in enumerate(traces):
            if i % 10 == 0 and i > 0:
                logger.info(f"Processed {i}/{len(traces)} traces, found {len(all_extracted_data)} matching...")
            
            try:
                # Fetch this specific trace with spans
                trace_with_spans = client.get_trace(trace.info.request_id)
                
                # Extract data
                data = _extract_full_trace_reflection_output_from_trace_with_spans(trace_with_spans)
                if data:
                    all_extracted_data.append(data)
                
                # Clean up to save memory
                del trace_with_spans
                if i % 50 == 0:  # Garbage collect every 50 traces
                    gc.collect()
                
            except Exception as e:
                logger.warning(f"Error fetching trace {trace.info.request_id}: {e}")
                continue
        
        logger.info(f"Extracted data from {len(all_extracted_data)} traces")
        return all_extracted_data
        
    except Exception as e:
        logger.error(f"Error retrieving full trace reflection traces from experiment '{experiment_name}': {e}")
        return []


def group_traces_by_question(trace_data_list: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Group trace data by question.
    
    Args:
        trace_data_list: List of trace data dictionaries (from extract_format_final_answer_data).
        
    Returns:
        Dictionary mapping question to list of trace data dictionaries.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    
    for trace_data in trace_data_list:
        question = trace_data.get('question')
        if question:
            if question not in grouped:
                grouped[question] = []
            grouped[question].append(trace_data)
    logger.info(f"Grouped traces into {len(grouped)} unique questions")
    return grouped


def _search_runs_by_tags(
    experiment_name: str,
    agent_type: str,
    attempt: Union[str, int],
    kind: str = 'eval',
    max_runs: int = 1000,
    lm_model: Optional[str] = None,
) -> List[Run]:
    """
    Search for runs by agent_type, attempt, kind, and optionally lm_model.
    
    Filters runs by tags: kind AND agent_type AND attempt.
    If lm_model is provided, also filters by params.lm_model to ensure only runs
    with the same language model are considered.
    
    Args:
        experiment_name: Name of the MLflow experiment.
        agent_type: Agent type tag value (e.g., 'vanilla', 'custom').
        attempt: Attempt number or string identifier.
        kind: Kind of run (e.g., 'eval', 'test'). Defaults to 'eval'.
        max_runs: Maximum number of runs to retrieve.
        lm_model: Optional LM model identifier (e.g., 'openrouter/x-ai/grok-4-fast').
            If provided, only runs with matching params.lm_model are returned.
        
    Returns:
        List of Run objects matching the criteria.
    """
    try:
        experiment_id = get_experiment_id_by_name(experiment_name)
        if not experiment_id:
            logger.warning(f"Cannot search runs: experiment '{experiment_name}' not found")
            return []
        
        # Build filter string for run tags
        attempt_str = str(attempt)
        filter_parts = [
            f"tags.kind = '{kind}'",
            f"tags.agent_type = '{agent_type}'",
            f"tags.attempt = '{attempt_str}'",
        ]
        
        # Add lm_model filter if provided
        if lm_model is not None:
            filter_parts.append(f"params.lm_model = '{lm_model}'")
        
        filter_string = " AND ".join(filter_parts)
        
        log_msg = (
            f"searching experiment '{experiment_name}' with filter_string: '{filter_string}'"
        )
        logger.info(log_msg)
        
        runs = mlflow.search_runs(
            experiment_ids=[experiment_id],
            filter_string=filter_string,
            output_format='list',
            max_results=max_runs,
        )
        runs = cast(List[Run], runs)
        
        logger.info(f"Found {len(runs)} matching {kind} runs")
        return runs
        
    except Exception as e:
        logger.error(f"Error searching {kind} runs: {e}")
        return []


def _extract_task_id_if_terminal(trace: Trace) -> Optional[str]:
    """
    Extract task_id from a trace if it has a terminal status AND extractable result.
    
    Uses the same extraction logic as prepare_test_submission to ensure consistency.
    A trace is considered terminal only if:
    1. Its task_status is 'completed' or 'failed'
    2. We can successfully extract a result (answer OR error)
    
    This prevents marking tasks as "done" when MLflow has corrupted/missing span data.
    
    Args:
        trace: MLflow Trace object.
        
    Returns:
        Task ID if trace has valid extractable result, None otherwise.
    """
    # Use the same extraction function that prepare_test_submission uses
    result = extract_all_task_results_for_eval(trace)
    
    if not result:
        return None
    
    task_id = result.get('task_id')
    task_status = result.get('task_status')
    answer = result.get('answer')
    error = result.get('error')
    
    # Only mark as terminal if:
    # 1. Has task_id
    # 2. Has terminal status (completed or failed)
    # 3. Has valid result data (answer OR error - at least one must be present)
    if task_id and task_status in {"completed", "failed"} and (answer is not None or error is not None):
        return task_id
    
    return None


def _list_task_ids_for_run_by_status(
    experiment_name: str,
    run_id: str,
    status: str,
    max_results: int,
    start_timestamp_ms: Optional[int] = None,
) -> Set[str]:
    """
    List task_ids for traces in a specific run that have a given terminal status.
    
    Uses include_spans=False for efficient lightweight filtering.
    Note: MLflow trace filters don't support OR or IN clauses, so we query each status separately.
    
    Args:
        experiment_name: Name of the MLflow experiment.
        run_id: Run ID to filter traces by.
        status: Terminal status to filter by ('completed' or 'failed').
        max_results: Maximum number of traces to retrieve.
        start_timestamp_ms: Optional timestamp in milliseconds for filtering.
        
    Returns:
        Set of task_ids for traces with the specified status.
    """
    if status not in {"completed", "failed"}:
        logger.warning(f"Invalid status '{status}'. Expected 'completed' or 'failed'")
        return set()
    
    filter_parts = [f"tags.task_status = '{status}'"]
    
    def extract_task_id(trace: Trace) -> Optional[Dict[str, str]]:
        task_id = _extract_task_id_if_terminal(trace)
        if task_id:
            return {"task_id": task_id}
        return None
    
    trace_data_list = _search_and_extract_traces(
        experiment_name=experiment_name,
        max_results=max_results,
        filter_parts=filter_parts,
        extract_fn=extract_task_id,
        description=f"task_ids with status '{status}'",
        start_timestamp_ms=start_timestamp_ms,
        include_spans=False,
        run_id=run_id,
    )
    
    # Extract task_ids from the list of dictionaries
    task_ids = {item["task_id"] for item in trace_data_list if item and "task_id" in item}
    logger.info(f"Found {len(task_ids)} unique task_ids with status '{status}' for run {run_id}")
    return task_ids


def _get_child_runs(experiment_name: str, parent_run_id: str) -> List[Run]:
    """
    Get all child runs for a given parent run.

    Args:
        experiment_name: Name of the MLflow experiment.
        parent_run_id: Parent run ID to search for children.

    Returns:
        List of child Run objects.
    """
    try:
        experiment_id = get_experiment_id_by_name(experiment_name)
        if not experiment_id:
            return []

        child_runs = mlflow.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{parent_run_id}'",
            output_format='list',
        )
        child_runs = cast(List[Run], child_runs)
        logger.info(f"Found {len(child_runs)} child runs for parent run {parent_run_id}")
        return child_runs

    except Exception as e:
        logger.error(f"Error finding child runs for {parent_run_id}: {e}")
        return []


def list_terminal_task_ids_for_eval(
    experiment_name: str,
    agent_type: str,
    attempt: Union[str, int],
    kind: str = 'eval',
    max_results_per_status: int = 5000,
    start_timestamp_ms: Optional[int] = None,
    lm_model: Optional[str] = None,
) -> Set[str]:
    """
    List all terminal task_ids (completed or failed) for runs matching agent_type, attempt, kind, and optionally lm_model.

    This function searches for runs first, then extracts task_ids from traces
    with terminal statuses (completed or failed) within those runs AND their child runs.
    Uses include_spans=False for efficient lightweight filtering.
    
    If lm_model is provided, only runs with matching params.lm_model are considered.
    This ensures resume mode only skips tasks that were completed with the same language model.

    Args:
        experiment_name: Name of the MLflow experiment.
        agent_type: Agent type tag value (e.g., 'vanilla', 'custom').
        attempt: Attempt number or string identifier.
        kind: Kind of run (e.g., 'eval', 'test'). Defaults to 'eval'.
        max_results_per_status: Maximum number of traces to retrieve per status (completed/failed).
        start_timestamp_ms: Optional timestamp in milliseconds. Only traces created after
            this timestamp will be retrieved.
        lm_model: Optional LM model identifier (e.g., 'openrouter/x-ai/grok-4-fast').
            If provided, only runs with matching params.lm_model are considered.

    Returns:
        Set of task_ids that have terminal status (completed or failed) across all matching runs.

    Example:
        ```python
        from exo.utils.mlflow_utils.trace_loader import list_terminal_task_ids_for_eval
        from exo.constants.mlflow import EXPERIMENT_NAME

        done_ids = list_terminal_task_ids_for_eval(
            experiment_name=EXPERIMENT_NAME,
            agent_type="vanilla",
            attempt=1,
            kind="eval",
            lm_model="openrouter/x-ai/grok-4-fast",
        )
        # Then filter your dataset: keep tasks whose task_id not in done_ids
        ```
    """
    # Step 1: Find all runs matching agent_type, attempt, kind, and optionally lm_model
    runs = _search_runs_by_tags(
        experiment_name=experiment_name,
        agent_type=agent_type,
        attempt=attempt,
        kind=kind,
        max_runs=1000,
        lm_model=lm_model,
    )

    if len(runs) == 0:
        log_msg = f"No {kind} runs found for agent_type='{agent_type}', attempt='{attempt}'"
        if lm_model:
            log_msg += f", lm_model='{lm_model}'"
        logger.warning(log_msg)
        return set()

    # Step 2: For each run, collect task_ids from 'completed' and 'failed' traces
    # Note: MLflow doesn't support OR/IN in trace filters, so we query each status separately
    
    all_task_ids: Set[str] = set()

    for run in runs:
        run_id = run.info.run_id

        # IMPORTANT: I tag the top level run, but then dspy puts the traces into a child run.
        # test runs are flat
        child_runs = _get_child_runs(experiment_name, run_id)
        runs_to_search = [run_id] + [child.info.run_id for child in child_runs]
        logger.info(f"Searching {len(runs_to_search)} runs")

        # Search traces in parent and all child runs
        for search_run_id in runs_to_search:
            # Get completed task_ids
            completed_ids = _list_task_ids_for_run_by_status(
                experiment_name=experiment_name,
                run_id=search_run_id,
                status="completed",
                max_results=max_results_per_status,
                start_timestamp_ms=start_timestamp_ms,
            )

            # Get failed task_ids
            failed_ids = _list_task_ids_for_run_by_status(
                experiment_name=experiment_name,
                run_id=search_run_id,
                status="failed",
                max_results=max_results_per_status,
                start_timestamp_ms=start_timestamp_ms,
            )

            # Union the sets
            all_task_ids.update(completed_ids)
            all_task_ids.update(failed_ids)

    log_msg = (
        f"Found {len(all_task_ids)} unique terminal task_ids across {len(runs)} runs "
        f"for agent_type='{agent_type}', attempt='{attempt}', kind='{kind}'"
    )
    if lm_model:
        log_msg += f", lm_model='{lm_model}'"
    logger.info(log_msg)
    return all_task_ids


def get_all_task_results_for_eval(
    experiment_name: str,
    agent_type: str,
    attempt: Union[str, int],
    kind: str = 'eval',
    max_results: int = 10000,
    run_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Get all task results (completed + failed + any other status) for runs matching criteria.
    
    Searches for runs matching agent_type, attempt, and kind, then extracts all traces
    from those runs and their child runs. Returns all traces regardless of status.
    
    Args:
        experiment_name: Name of the MLflow experiment.
        agent_type: Agent type tag value (e.g., 'vanilla', 'custom').
        attempt: Attempt number or string identifier.
        kind: Kind of run (e.g., 'eval', 'test'). Defaults to 'eval'.
        max_results: Maximum number of traces to retrieve per run.
        run_ids: Optional list of specific MLflow run IDs to filter by. If provided,
            only results from these runs (and their children) will be included.
        
    Returns:
        List of dictionaries containing task_id, answer, error, task_status, level,
        timestamp, and trace_id for all traces found.
    """
    # Step 1: Find all runs matching agent_type, attempt, and kind
    runs = _search_runs_by_tags(
        experiment_name=experiment_name,
        agent_type=agent_type,
        attempt=attempt,
        kind=kind,
        max_runs=1000,
    )

    if len(runs) == 0:
        logger.warning(f"No {kind} runs found for agent_type='{agent_type}', attempt='{attempt}'")
        return []

    # Filter by run_ids if provided
    if run_ids:
        run_ids_set = set(run_ids)
        runs = [run for run in runs if run.info.run_id in run_ids_set]
        logger.info(f"Filtered to {len(runs)} runs matching provided run_ids")
        
        if len(runs) == 0:
            logger.warning(f"No runs found matching provided run_ids: {run_ids}")
            return []

    # Step 2: For each run, collect all traces (all statuses)
    all_trace_data: List[Dict[str, Any]] = []

    for run in runs:
        run_id = run.info.run_id

        # Get child runs (where traces are actually stored)
        child_runs = _get_child_runs(experiment_name, run_id)
        runs_to_search = [run_id] + [child.info.run_id for child in child_runs]
        logger.info(f"Searching {len(runs_to_search)} child runs for parent run {run_id}")

        # Search traces in all child runs (no status filter - get ALL traces)
        for search_run_id in runs_to_search:
            # Search for all traces with task_id (no status filter)
            filter_parts = [f"tags.{TASK_ID_KEY} != ''"]
            
            run_traces = _search_and_extract_traces(
                experiment_name=experiment_name,
                max_results=max_results,
                filter_parts=filter_parts,
                extract_fn=extract_all_task_results_for_eval,
                description="all task results",
                start_timestamp_ms=None,
                include_spans=False,
                run_id=search_run_id,
            )
            
            all_trace_data.extend(run_traces)

    logger.info(
        f"Found {len(all_trace_data)} total traces across {len(runs)} runs "
        f"for agent_type='{agent_type}', attempt='{attempt}', kind='{kind}'"
    )
    return all_trace_data

# DEBUGGING
# python -m exo.utils.mlflow_utils.trace_loader
if __name__ == "__main__":
    
    import logging
    logging.basicConfig(level=logging.INFO)

    from exo.utils.mlflow_utils.trace_loader import list_terminal_task_ids_for_eval
    from exo.constants.mlflow import EXPERIMENT_NAME

    done_ids = list_terminal_task_ids_for_eval(
        experiment_name=EXPERIMENT_NAME,
        agent_type="vanilla",
        attempt=1,
    )
    # Then filter your dataset: keep tasks whose task_id not in done_ids
    logger.info(f"Total done_ids: {len(done_ids)}")
    for task_id in done_ids:
        logger.info(f"Done task_id: {task_id}")

