"""
Create training examples for FormatFinalAnswerModule from MLflow traces.

This script searches MLflow experiment 2 for FormatFinalAnswerModule.forward spans,
extracts the question and raw_answer inputs, and matches them with ground truth
answers from the GAIA dataset.

The output still needs to be filtered to remove examples that can't be formatted into correct answer (just wrong).

Probably best off cherry picking examples for train and val.

Usage:
    python -m gaia.examples.create_format_final_answer_examples
    python -m gaia.examples.create_format_final_answer_examples --max-results 100
    python -m gaia.examples.create_format_final_answer_examples --days 7
"""
import argparse
import gc
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import dspy
from mlflow.tracking import MlflowClient

from gaia.dataset.loader import load_dataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)


def calculate_start_timestamp(days: Optional[int]) -> Optional[int]:
    """
    Calculate start timestamp in milliseconds from days ago.
    
    Args:
        days: Number of days to look back. None means no filter.
        
    Returns:
        Timestamp in milliseconds, or None if days is None.
    """
    if days is None:
        return None
    
    start_datetime = datetime.now(timezone.utc) - timedelta(days=days)
    start_timestamp_ms = int(start_datetime.timestamp() * 1000)
    
    logger.info(f"Filtering to traces from last {days} days (since {start_datetime.isoformat()})")
    return start_timestamp_ms


def extract_format_final_answer_spans(
    experiment_id: str,
    max_results: int = 1000,
    start_timestamp_ms: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Search MLflow traces for FormatFinalAnswerModule.forward spans with pagination.
    
    Uses MlflowClient with pagination to handle large result sets without getting killed.
    
    Args:
        experiment_id: MLflow experiment ID to search.
        max_results: Maximum number of traces to retrieve.
        start_timestamp_ms: Optional timestamp filter (milliseconds since epoch).
        
    Returns:
        List of dictionaries containing span data with question, raw_answer, and task_id.
        Keeps only unique raw_answers per task_id.
    """
    # Build filter string
    filter_parts = []
    if start_timestamp_ms is not None:
        filter_parts.append(f"timestamp >= {start_timestamp_ms}")
    filter_string = " AND ".join(filter_parts) if filter_parts else None
    
    logger.info(f"Searching experiment {experiment_id} for traces...")
    if start_timestamp_ms:
        start_dt = datetime.fromtimestamp(start_timestamp_ms / 1000, tz=timezone.utc)
        logger.info(f"Filtering to traces since {start_dt.isoformat()}")
    
    # Use MlflowClient for pagination (recommended for large queries to avoid timeouts)
    client = MlflowClient()
    
    extracted_spans = []
    page_token: Optional[str] = None
    total_fetched = 0
    page_num = 0

    # task_id -> unique raw_answers
    raw_answer_map: dict[str, set[str]] = {}
    
    while total_fetched < max_results:
        page_num += 1
        page_size = 5
        logger.info(f"Fetching page {page_num} (up to {page_size} traces)...")
        
        # Search using client with pagination
        paged_list = client.search_traces(
            experiment_ids=[experiment_id],
            filter_string=filter_string,
            max_results=page_size,
            order_by=["timestamp DESC"],
            page_token=page_token,
            include_spans=True,
        )
        
        if len(paged_list) == 0:
            logger.info("No more traces found")
            break
        
        # Extract FormatFinalAnswerModule.forward spans from this page
        for trace in paged_list:
            # Get task_id from trace tags
            task_id = trace.info.tags.get('task_id')
            if not task_id:
                logger.debug(f"Trace {trace.info.request_id} has no task_id tag. skipping")
                continue

            task_answers = raw_answer_map.get(task_id)
            if not task_answers:
                task_answers = set()
                raw_answer_map[task_id] = task_answers
            
            # Use trace.search_spans() to efficiently filter for FormatFinalAnswerModule.forward spans
            matching_spans = trace.search_spans(name="FormatFinalAnswerModule.forward")
            
            for span in matching_spans:
                inputs = getattr(span, 'inputs', {}) or {}
                outputs = getattr(span, 'outputs', {}) or {}
                
                question = inputs.get('question')
                raw_answer = inputs.get('raw_answer')
                formatted_answer = outputs.get('formatted_answer')

                if not isinstance(raw_answer, str):
                    logger.warning(f"Raw answer is not a string: '{raw_answer}'. skipping")
                    continue

                if raw_answer in task_answers:
                    continue
                
                if question and raw_answer:
                    extracted_spans.append({
                        'task_id': task_id,
                        'question': question,
                        'raw_answer': raw_answer,
                        'formatted_answer': formatted_answer,
                        'trace_id': trace.info.request_id,
                    })
                    
                    task_answers.add(raw_answer)
        
        total_fetched += len(paged_list)
        logger.info(f"Fetched {len(paged_list)} traces (total: {total_fetched}, extracted: {len(extracted_spans)} spans)")
        
        # Get next page token
        page_token = paged_list.token if hasattr(paged_list, 'token') else None
        if page_token is None:
            logger.info("No more pages available")
            break
        # helps w/ not getting killed, presumably for OOM
        del paged_list
        gc.collect()
    
    logger.info(f"Extracted {len(extracted_spans)} FormatFinalAnswerModule.forward spans from {total_fetched} traces")
    return extracted_spans


def match_with_ground_truth(
    span_data: List[Dict[str, Any]],
    dataset_split: str = 'validation'
) -> List[dspy.Example]:
    """
    Match extracted spans with ground truth answers from GAIA dataset.
    
    Args:
        span_data: List of span data dictionaries with task_id, question, raw_answer.
        dataset_split: GAIA dataset split to load for ground truth.
        
    Returns:
        List of dspy.Example objects with question, raw_answer, and ground truth answer.
    """
    # Load GAIA dataset
    logger.info(f"Loading GAIA {dataset_split} split for ground truth...")
    df = load_dataset(split=dataset_split)
    
    # Create mapping of task_id to ground truth answer
    ground_truth = {}
    for _, row in df.iterrows():
        task_id = row.get('task_id')
        answer = row.get('Final answer')
        if task_id and answer:
            ground_truth[task_id] = answer
    
    logger.info(f"Loaded {len(ground_truth)} ground truth answers")
    
    # Match spans with ground truth
    examples = []
    matched_count = 0
    for span in span_data:
        task_id = span.get('task_id')
        if task_id and task_id in ground_truth:
            example = dspy.Example(
                question=span['question'],
                raw_answer=span['raw_answer'],
                answer=ground_truth[task_id],  # Ground truth from dataset
                task_id=task_id,  # Include task_id for reference but not as input
                formatted_answer=span['formatted_answer'], # output
            ).with_inputs('question', 'raw_answer')
            examples.append(example)
            matched_count += 1
    
    logger.info(f"Matched {matched_count} spans with ground truth answers")
    return examples


def save_examples(examples: List[dspy.Example], output_path: str) -> None:
    """
    Save examples to JSON file, grouped by task_id.
    
    Args:
        examples: List of dspy.Example objects to save.
        output_path: Path to output JSON file.
    """
    # Sort examples by task_id to group them together in the output
    sorted_examples = sorted(examples, key=lambda ex: ex.task_id)
    
    # Convert examples to dictionaries
    examples_data = []
    for ex in sorted_examples:
        # Extract all fields from the example
        ex_dict = {
            'task_id': ex.task_id,
            'question': ex.question,
            'answer': ex.answer,
            'raw_answer': ex.raw_answer,
            'formatted_answer': ex.formatted_answer,
        }
        examples_data.append(ex_dict)
    
    # Ensure output directory exists
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # Save to JSON
    with open(output_path, 'w') as f:
        json.dump(examples_data, f, indent=2)
    
    logger.info(f"Saved {len(examples)} examples to {output_path}")


def main() -> None:
    """Main function to extract and save FormatFinalAnswer examples."""
    parser = argparse.ArgumentParser(
        description="Extract FormatFinalAnswerModule examples from MLflow traces"
    )
    parser.add_argument(
        '--experiment-id',
        type=str,
        default='2',
        help='MLflow experiment ID to search (default: 2)'
    )
    parser.add_argument(
        '--max-results',
        type=int,
        default=1000,
        help='Maximum number of traces to retrieve (default: 1000)'
    )
    parser.add_argument(
        '--days',
        type=int,
        default=None,
        help='Filter to traces from last N days (default: no filter)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='/app/gaia/examples/data/format_final_answer.json',
        help='Output JSON file path (default: /app/gaia/examples/data/format_final_answer.json)'
    )
    parser.add_argument(
        '--dataset-split',
        type=str,
        default='validation',
        choices=['train', 'validation', 'test'],
        help='GAIA dataset split to use for ground truth (default: validation)'
    )
    
    args = parser.parse_args()
    
    logger.info("Starting FormatFinalAnswer example extraction...")
    logger.info(f"Experiment ID: {args.experiment_id}")
    logger.info(f"Max results: {args.max_results}")
    logger.info(f"Output: {args.output}")
    
    # Calculate timestamp filter if specified
    start_timestamp_ms = calculate_start_timestamp(args.days)
    
    # Extract spans from MLflow
    span_data = extract_format_final_answer_spans(
        experiment_id=args.experiment_id,
        max_results=args.max_results,
        start_timestamp_ms=start_timestamp_ms,
    )
    
    if not span_data:
        logger.warning("No FormatFinalAnswerModule.forward spans found")
        return
    
    # Match with ground truth
    examples = match_with_ground_truth(
        span_data=span_data,
        dataset_split=args.dataset_split,
    )
    
    if not examples:
        logger.warning("No examples matched with ground truth")
        return
    
    # Save examples
    save_examples(examples, args.output)
    
    # Log summary statistics
    unique_task_ids = set(ex.task_id for ex in examples if hasattr(ex, 'task_id'))
    logger.info(f"Summary: {len(examples)} total examples from {len(unique_task_ids)} unique task IDs")
    
    logger.info("Done!")


if __name__ == '__main__':
    main()

