"""
Score GAIA evaluation results by agent_type and attempt.

CLI Usage:
    python -m gaia.score_evaluation --agent_type custom --attempt 1
    python -m gaia.score_evaluation --agent_type vanilla --attempt 2 --detailed
    python -m gaia.score_evaluation --agent_type exo-unoptimized --attempt 1 --detailed
    python -m gaia.score_evaluation --agent_type exo-default --attempt 1 --detailed
    python -m gaia.score_evaluation --agent_type exo-distilled --attempt 1 --detailed # this one I believe is first distillation
    python -m gaia.score_evaluation --agent_type exo-distilled --attempt 2 --detailed # this one I believe is second distillation (latest)
    python -m gaia.score_evaluation --agent_type custom --attempt 1 --experiment_name my-experiment
    python -m gaia.score_evaluation --agent_type custom --attempt 1 --run_ids run1 run2 run3
"""
import argparse
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple, Union, cast
import pandas as pd

# ANSI color codes (works on Linux and Mac OS)
class Fore:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'

class Style:
    RESET_ALL = '\033[0m'

from exo.utils.mlflow_utils.trace_loader import get_all_task_results_for_eval
from exo.constants.mlflow import EXPERIMENT_NAME
from gaia.dataset.loader import (
    get_static_train_val_split,
    remove_blacklisted_tasks,
    ANSWER_OVERRIDES,
)
from gaia.scorer import question_scorer

logger = logging.getLogger(__name__)


def setup_logging(log_file: str) -> None:
    """Set up logging to both file and console."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )


def deduplicate_task_results(
    trace_data_list: List[Dict[str, Any]]
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """
    Deduplicate task results by task_id, keeping the first by timestamp with terminal status.
    
    Args:
        trace_data_list: List of trace data dictionaries.
        
    Returns:
        Tuple of (deduplicated_results_dict, duplicates_dict) where:
        - deduplicated_results_dict: Maps task_id to the selected result
        - duplicates_dict: Maps task_id to list of all duplicate results (for logging)
    """
    # Group by task_id
    grouped_by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for trace_data in trace_data_list:
        task_id = trace_data.get('task_id')
        if task_id:
            grouped_by_task[task_id].append(trace_data)
    
    deduplicated: Dict[str, Dict[str, Any]] = {}
    duplicates: Dict[str, List[Dict[str, Any]]] = {}
    
    for task_id, results in grouped_by_task.items():
        if len(results) == 1:
            deduplicated[task_id] = results[0]
        else:
            # Multiple results for same task_id - need to deduplicate
            # Sort by timestamp (ascending), prioritizing terminal statuses
            def sort_key(r: Dict[str, Any]) -> Tuple[bool, bool, int]:
                # Terminal statuses first (completed, failed)
                is_terminal = r.get('task_status', '') in {'completed', 'failed'}
                # Prefer traces with outputs (answer is not None)
                has_output = r.get('answer') is not None or r.get('error') is not None
                timestamp = r.get('timestamp') or 0
                # Return (not_terminal, not_has_output, timestamp) so terminal=True comes first,
                # then has_output=True comes first, then earliest timestamp
                # Use large number for missing timestamps to put them last
                timestamp = timestamp if timestamp > 0 else 9999999999999
                return (not is_terminal, not has_output, timestamp)
            
            sorted_results = sorted(results, key=sort_key)
            # Store sorted list in duplicates so logging shows correct order
            duplicates[task_id] = sorted_results
            # Keep the first one (terminal status with earliest timestamp, or earliest timestamp if no terminal)
            deduplicated[task_id] = sorted_results[0]
    
    return deduplicated, duplicates


def format_timestamp(timestamp_ms: Optional[int]) -> str:
    """Format timestamp in milliseconds to readable string."""
    if timestamp_ms is None:
        return "N/A"
    try:
        dt = datetime.fromtimestamp(timestamp_ms / 1000)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, OSError):
        return "N/A"


def compute_metrics(
    results: Dict[str, Dict[str, Any]],
    ground_truth: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Compute aggregate metrics from results.
    
    Args:
        results: Dictionary mapping task_id to result dict with answer, error, task_status, level.
        ground_truth: Dictionary mapping task_id to ground truth dict with answer and level.
        
    Returns:
        Dictionary with metrics including overall accuracy, success rate, and breakdown by level.
    """
    total_tasks = len(ground_truth)
    attempted_tasks = len(results)
    missing_tasks = total_tasks - attempted_tasks
    
    # Count correct, completed, failed by level
    correct_by_level: Dict[int, int] = defaultdict(int)
    completed_by_level: Dict[int, int] = defaultdict(int)
    failed_by_level: Dict[int, int] = defaultdict(int)
    total_by_level: Dict[int, int] = defaultdict(int)
    
    overall_correct = 0
    overall_completed = 0
    overall_failed = 0
    
    for task_id, result in results.items():
        gt = ground_truth.get(task_id)
        if not gt:
            continue
        
        level = result.get('level') or gt.get('level')
        if level:
            total_by_level[level] += 1
        
        task_status = result.get('task_status', '')
        
        if task_status == 'completed':
            overall_completed += 1
            if level:
                completed_by_level[level] += 1
            
            # Check if answer is correct
            answer = result.get('answer')
            gt_answer = gt.get('answer')
            if answer is not None and gt_answer:
                is_correct = question_scorer(answer, gt_answer)
                if is_correct:
                    overall_correct += 1
                    if level:
                        correct_by_level[level] += 1
        elif task_status == 'failed':
            overall_failed += 1
            if level:
                failed_by_level[level] += 1
    
    # Count missing tasks by level
    missing_by_level: Dict[int, int] = defaultdict(int)
    for task_id, gt in ground_truth.items():
        if task_id not in results:
            level = gt.get('level')
            if level:
                missing_by_level[level] += 1
    
    metrics = {
        'total_tasks': total_tasks,
        'attempted_tasks': attempted_tasks,
        'missing_tasks': missing_tasks,
        'overall_correct': overall_correct,
        'overall_completed': overall_completed,
        'overall_failed': overall_failed,
        'correct_by_level': dict(correct_by_level),
        'completed_by_level': dict(completed_by_level),
        'failed_by_level': dict(failed_by_level),
        'total_by_level': dict(total_by_level),
        'missing_by_level': dict(missing_by_level),
    }
    
    return metrics


def print_summary(
    agent_type: str,
    attempt: Union[str, int],
    metrics: Dict[str, Any],
    duplicates: Dict[str, List[Dict[str, Any]]]
) -> None:
    """Print summary statistics."""
    print(f"\n{'='*50}")
    print(f"=== GAIA Evaluation Results ===")
    print(f"{'='*50}")
    print(f"Agent Type: {agent_type}")
    print(f"Attempt: {attempt}")
    print(f"Total Tasks in Dataset: {metrics['total_tasks']}")
    print(f"Tasks Attempted: {metrics['attempted_tasks']}")
    print(f"Missing Tasks: {metrics['missing_tasks']}")
    
    # Duplicate detection
    if duplicates:
        print(f"\n=== Duplicate Detection ===")
        print(f"Found {len(duplicates)} duplicate task_ids (kept first by timestamp with terminal status):")
        for task_id, dup_results in list(duplicates.items())[:10]:  # Show first 10
            kept = dup_results[0]
            kept_time = format_timestamp(kept.get('timestamp'))
            print(f"  - {task_id}: {len(dup_results)} runs (kept run from {kept_time})")
        if len(duplicates) > 10:
            print(f"  ... and {len(duplicates) - 10} more duplicates")
    else:
        print(f"\n=== Duplicate Detection ===")
        print("No duplicates found.")
    
    # Missing tasks
    if metrics['missing_tasks'] > 0:
        print(f"\n=== Missing Tasks ===")
        print(f"{metrics['missing_tasks']} tasks not attempted:")
        for level in sorted(metrics['missing_by_level'].keys()):
            count = metrics['missing_by_level'][level]
            print(f"  Level {level}: {count} missing")
    
    # Aggregate metrics
    print(f"\n=== Aggregate Metrics ===")
    attempted = metrics['attempted_tasks']
    correct = metrics['overall_correct']
    completed = metrics['overall_completed']
    failed = metrics['overall_failed']
    
    accuracy_pct = (correct / attempted * 100) if attempted > 0 else 0.0
    success_pct = (completed / attempted * 100) if attempted > 0 else 0.0
    failure_pct = (failed / attempted * 100) if attempted > 0 else 0.0
    
    print(f"Overall Accuracy: {correct}/{attempted} ({accuracy_pct:.1f}%)")
    print(f"Success Rate (Completed): {completed}/{attempted} ({success_pct:.1f}%)")
    print(f"Failure Rate: {failed}/{attempted} ({failure_pct:.1f}%)")
    
    # By level
    print(f"\nBy Level:")
    for level in sorted(metrics['total_by_level'].keys()):
        level_total = metrics['total_by_level'][level]
        level_correct = metrics['correct_by_level'].get(level, 0)
        level_completed = metrics['completed_by_level'].get(level, 0)
        level_failed = metrics['failed_by_level'].get(level, 0)
        
        level_accuracy_pct = (level_correct / level_total * 100) if level_total > 0 else 0.0
        level_success_pct = (level_completed / level_total * 100) if level_total > 0 else 0.0
        level_failure_pct = (level_failed / level_total * 100) if level_total > 0 else 0.0
        
        print(
            f"  Level {level}: {level_correct}/{level_total} ({level_accuracy_pct:.1f}%) | "
            f"Success: {level_completed}/{level_total} ({level_success_pct:.1f}%) | "
            f"Failed: {level_failed}/{level_total} ({level_failure_pct:.1f}%)"
        )


def print_detailed_results(
    results: Dict[str, Dict[str, Any]],
    ground_truth: Dict[str, Dict[str, Any]]
) -> None:
    """Print detailed results for each task with color coding."""
    print(f"\n{'='*50}")
    print(f"=== Detailed Results ===")
    print(f"{'='*50}")
    
    # Sort by level then task_id
    def sort_key(item: Tuple[str, Dict[str, Any]]) -> Tuple[int, str]:
        task_id, result = item
        level = result.get('level') or ground_truth.get(task_id, {}).get('level', 0)
        return (level, task_id)
    
    sorted_items = sorted(results.items(), key=sort_key)
    
    for task_id, result in sorted_items:
        gt = ground_truth.get(task_id, {})
        level = result.get('level') or gt.get('level', '?')
        task_status = result.get('task_status', 'unknown')
        answer = result.get('answer')
        error = result.get('error')
        gt_answer = gt.get('answer', 'N/A')
        
        # Determine color based on status and correctness
        if task_status == 'failed':
            color = Fore.YELLOW
            status_str = "FAILED"
            result_str = f"Error: {error[:200] if error else 'N/A'}"
            # import pdb; pdb.set_trace()
        elif task_status == 'completed':
            if answer is not None and gt_answer != 'N/A':
                is_correct = question_scorer(answer, gt_answer)
                if is_correct:
                    color = Fore.GREEN
                    status_str = "CORRECT"
                else:
                    color = Fore.RED
                    status_str = "WRONG"
            else:
                color = Fore.YELLOW
                status_str = "COMPLETED (no answer)"
            result_str = f"Answer: {answer[:200] if answer else 'N/A'}"
        else:
            color = Fore.YELLOW
            status_str = task_status.upper()
            result_str = f"Answer: {answer[:200] if answer else 'N/A'}"
        
        print(f"{color}Task {task_id} | Level {level} | {status_str}")
        print(f"  {result_str}")
        print(f"  Ground Truth: {gt_answer[:200] if gt_answer != 'N/A' else 'N/A'}{Style.RESET_ALL}")


def main():
    parser = argparse.ArgumentParser(
        description="Score GAIA evaluation results by agent_type and attempt"
    )
    parser.add_argument(
        "--agent_type",
        type=str,
        required=True,
        # custom is deprecated agent_type for what is now called 'exo-default'
        choices=["custom", "exo-default", "exo-unoptimized", "exo-distilled", "vanilla"],
        help="Agent type to score"
    )
    parser.add_argument(
        "--attempt",
        type=int,
        required=True,
        help="Attempt number or identifier"
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {EXPERIMENT_NAME})"
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Print detailed results for each task"
    )
    parser.add_argument(
        "--run_ids",
        type=str,
        nargs="+",
        help="Optional list of MLflow run IDs to filter results by"
    )
    
    args = parser.parse_args()
    
    # Set up logging
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = f"/app/data/logs/gaia/score_evaluation_{timestamp}.log"
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    setup_logging(log_file)
    
    logger.info(f"Scoring evaluation results for agent_type={args.agent_type}, attempt={args.attempt}")
    if args.run_ids:
        logger.info(f"Filtering by run_ids: {args.run_ids}")
    
    # Load ground truth dataset using the loader's function
    logger.info("Loading ground truth dataset...")
    train_df, val_df = get_static_train_val_split()
    
    # Remove blacklisted tasks before combining
    train_df = remove_blacklisted_tasks(train_df)
    val_df = remove_blacklisted_tasks(val_df)
    
    # Combine train and val for ground truth
    full_df = pd.concat([train_df, val_df], ignore_index=True)
    
    # Create ground truth dictionary with answer overrides applied
    ground_truth: Dict[str, Dict[str, Any]] = {}
    for _, row in full_df.iterrows():
        task_id = str(row.get('task_id', ''))
        
        # Apply answer overrides from loader
        if task_id in ANSWER_OVERRIDES:
            answer = ANSWER_OVERRIDES[task_id]
            logger.debug(f"Using override answer for task {task_id}")
        else:
            answer = str(row.get('Final answer', ''))
        
        level = cast(int, row.get('Level', 0))
        ground_truth[task_id] = {'answer': answer, 'level': level}
    
    logger.info(f"Loaded {len(ground_truth)} ground truth tasks (after blacklist filter)")
    
    # Get all task results from MLflow
    logger.info("Loading task results from MLflow...")
    trace_data_list = get_all_task_results_for_eval(
        experiment_name=args.experiment_name,
        agent_type=args.agent_type,
        attempt=args.attempt,
        max_results=10000,
        run_ids=args.run_ids,
    )
    
    logger.info(f"Found {len(trace_data_list)} traces")
    
    # Deduplicate by task_id
    logger.info("Deduplicating task results...")
    results, duplicates = deduplicate_task_results(trace_data_list)
    logger.info(f"Deduplicated to {len(results)} unique tasks")
    
    # Compute metrics
    logger.info("Computing metrics...")
    metrics = compute_metrics(results, ground_truth)
    
    # Print summary
    print_summary(args.agent_type, args.attempt, metrics, duplicates)
    
    # Print detailed results if requested
    if args.detailed:
        print_detailed_results(results, ground_truth)
    
    logger.info("Scoring complete")


if __name__ == "__main__":
    main()
