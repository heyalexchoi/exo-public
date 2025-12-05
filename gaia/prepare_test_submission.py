"""
Prepare GAIA test submission file from MLflow traces.

This script retrieves task results from MLflow for a specific agent_type and attempt,
validates them against the test dataset, and generates a JSONL submission file.

CLI Usage:
    python -m gaia.prepare_test_submission --agent_type vanilla --attempt 1
    python -m gaia.prepare_test_submission --agent_type exo-unoptimized --attempt 1
    python -m gaia.prepare_test_submission --agent_type exo-distilled --attempt 1 --fill-missing
    python -m gaia.prepare_test_submission --agent_type vanilla --attempt 1 --fill-missing
"""
import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple, Union, cast
import pandas as pd
from exo.utils.mlflow_utils.trace_loader import get_all_task_results_for_eval
from exo.constants.mlflow import EXPERIMENT_NAME
from gaia.dataset.loader import load_dataset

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
            duplicates[task_id] = results
            
            # Sort by timestamp (ascending), prioritizing terminal statuses
            def sort_key(r: Dict[str, Any]) -> Tuple[bool, int]:
                # Terminal statuses first (completed, failed)
                is_terminal = r.get('task_status', '') in {'completed', 'failed'}
                timestamp = r.get('timestamp') or 0
                # Return (not_terminal, timestamp) so terminal=True comes first, then earliest timestamp
                # Use large number for missing timestamps to put them last
                timestamp = timestamp if timestamp > 0 else 9999999999999
                return (not is_terminal, timestamp)
            
            sorted_results = sorted(results, key=sort_key)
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


def validate_submission_answers(
    submission_answers: Dict[str, Dict[str, Any]],
    test_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Validate that our answer set meets GAIA submission requirements.
    
    Checks that submission_answers has all required test tasks and correct distribution.
    
    Args:
        submission_answers: Dictionary mapping task_id to answer dict (YOUR ANSWERS)
        test_df: DataFrame with test dataset (must have 'task_id' and 'Level' columns)
        
    Returns:
        Dictionary with validation metrics and lists of missing/extra/errored task_ids
    """
    test_task_ids = test_df['task_id'].tolist()
    test_task_ids_set = set(test_task_ids)
    submission_answers_task_ids_set = set(submission_answers.keys())

    if len(submission_answers) != len(submission_answers_task_ids_set):
        raise ValueError("Submission answers has duplicate task_ids")
    
    # Find missing and extra task_ids in YOUR ANSWERS
    missing_task_ids = list(test_task_ids_set - submission_answers_task_ids_set)
    extra_task_ids = list(submission_answers_task_ids_set - test_task_ids_set)
    
    # Count successes (has answer) vs errors (no answer or has error)
    successful_tasks = []
    errored_tasks = []
    error_details: Dict[str, str] = {}
    
    for task_id, answer_data in submission_answers.items():
        # Skip extra task_ids not in test set
        if task_id not in test_task_ids_set:
            continue
            
        task_status = answer_data.get('task_status', '')
        answer = answer_data.get('answer')
        error = answer_data.get('error')
        
        # Success = completed with an answer
        # Note: even if status is 'completed', if there's no answer it's considered an error
        if task_status == 'completed' and answer is not None:
            successful_tasks.append(task_id)
        else:
            errored_tasks.append(task_id)
            # Store error details
            if error:
                error_details[task_id] = error
            elif answer is None:
                error_details[task_id] = "No answer provided (answer is None)"
            else:
                error_details[task_id] = f"Task status: {task_status}"
    
    # Log error for any missing tasks in answer set
    if missing_task_ids:
        for task_id in missing_task_ids:
            logger.error(f"CRITICAL - Missing task_id in YOUR RESULTS: {task_id}")
    
    total_test_tasks = len(test_task_ids)
    num_successful = len(successful_tasks)
    num_errored = len(errored_tasks)
    num_missing = len(missing_task_ids)
    
    # Calculate rates
    success_rate = (num_successful / total_test_tasks * 100) if total_test_tasks > 0 else 0.0
    error_rate = (num_errored / total_test_tasks * 100) if total_test_tasks > 0 else 0.0
    missing_rate = (num_missing / total_test_tasks * 100) if total_test_tasks > 0 else 0.0
    
    return {
        'total_test_tasks': total_test_tasks,
        'num_successful': num_successful,
        'num_errored': num_errored,
        'num_missing': num_missing,
        'success_rate': success_rate,
        'error_rate': error_rate,
        'missing_rate': missing_rate,
        'missing_task_ids': sorted(missing_task_ids),
        'extra_task_ids': sorted(extra_task_ids),
        'errored_task_ids': sorted(errored_tasks),
        'error_details': error_details,
    }


def write_jsonl_submission(
    results: Dict[str, Dict[str, Any]],
    output_path: str,
    test_task_ids: List[str]
) -> int:
    """
    Write results to JSONL submission file.
    
    STRICT: Ensures ALL test task_ids are included in the submission.
    All tasks must be present in results (no missing tasks allowed).
    
    Args:
        results: Dictionary mapping task_id to result dict (must contain ALL test task_ids)
        output_path: Path to output JSONL file
        test_task_ids: List of task_ids from the test set
        
    Returns:
        Number of entries written
        
    Raises:
        ValueError: If there are any missing tasks
    """
    # Check for missing tasks - NONE should be missing at this point
    test_task_ids_set = set(test_task_ids)
    result_task_ids_set = set(results.keys())
    missing_task_ids = test_task_ids_set - result_task_ids_set
    
    if missing_task_ids:
        error_msg = f"CRITICAL: {len(missing_task_ids)} task(s) are missing from results (cannot create valid submission)"
        logger.error(error_msg)
        for task_id in sorted(missing_task_ids)[:20]:
            logger.error(f"  Missing: {task_id}")
        if len(missing_task_ids) > 20:
            logger.error(f"  ... and {len(missing_task_ids) - 20} more")
        raise ValueError(error_msg)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    written_count = 0
    with open(output_path, 'w') as f:
        # Write entry for EVERY task_id in test set
        for task_id in sorted(test_task_ids):
            result = results[task_id]
            answer = result.get('answer')
            # Convert None to empty string
            if answer is None:
                answer = ""
            
            # Ensure entry has required keys
            entry = {
                'task_id': task_id,
                'model_answer': answer,
            }
            
            f.write(json.dumps(entry) + '\n')
            written_count += 1
    
    return written_count


def print_validation_report(
    validation: Dict[str, Any],
    duplicates: Dict[str, List[Dict[str, Any]]],
    agent_type: str,
    attempt: Union[str, int]
) -> None:
    """Print validation report."""
    print(f"\n{'='*60}")
    print(f"=== GAIA Test Submission Validation Report ===")
    print(f"{'='*60}")
    print(f"Agent Type: {agent_type}")
    print(f"Attempt: {attempt}")
    print(f"\n=== Coverage ===")
    print(f"Total test set tasks: {validation['total_test_tasks']}")
    print(f"Successful (with answer): {validation['num_successful']} ({validation['success_rate']:.1f}%)")
    print(f"Errored (no answer/error): {validation['num_errored']} ({validation['error_rate']:.1f}%)")
    print(f"Missing (no result): {validation['num_missing']} ({validation['missing_rate']:.1f}%)")
    
    # Duplicates
    if duplicates:
        print(f"\n=== Duplicate Detection ===")
        print(f"Found {len(duplicates)} duplicate task_ids (kept first by timestamp with terminal status):")
        for task_id, dup_results in list(duplicates.items())[:10]:
            kept = dup_results[0]
            kept_time = format_timestamp(kept.get('timestamp'))
            print(f"  - {task_id}: {len(dup_results)} runs (kept run from {kept_time})")
        if len(duplicates) > 10:
            print(f"  ... and {len(duplicates) - 10} more duplicates")
    
    # Missing tasks
    if validation['missing_task_ids']:
        print(f"\n{'='*60}")
        print(f"=== ❌❌❌  CRITICAL: MISSING TASKS ❌❌❌  ===")
        print(f"{'='*60}")
        print(f"ERROR: {len(validation['missing_task_ids'])} task(s) have NO results!")
        print(f"Submission CANNOT be created without these tasks:")
        for task_id in validation['missing_task_ids'][:20]:
            print(f"  ❌ {task_id}")
        if len(validation['missing_task_ids']) > 20:
            print(f"  ... and {len(validation['missing_task_ids']) - 20} more missing tasks")
    
    # Extra tasks (not in test set)
    if validation['extra_task_ids']:
        print(f"\n=== Extra Tasks (not in test set) ===")
        print(f"WARNING: {len(validation['extra_task_ids'])} results for tasks not in test set (will be excluded):")
        for task_id in validation['extra_task_ids'][:10]:
            print(f"  - {task_id}")
        if len(validation['extra_task_ids']) > 10:
            print(f"  ... and {len(validation['extra_task_ids']) - 10} more extra tasks")
    
    # Errored tasks
    if validation['errored_task_ids']:
        print(f"\n=== Errored Tasks ===")
        print(f"WARNING: {len(validation['errored_task_ids'])} tasks completed with errors or no answer:")
        error_details = validation['error_details']
        for task_id in validation['errored_task_ids']:
            error_msg = error_details.get(task_id, "Unknown error")
            # Truncate long error messages by removing everything after first newline
            error_msg = error_msg.split('\n')[0]
            print(f"  - {task_id}: {error_msg}")
    
    # Log summary to file for record-keeping
    logger.info(
        f"Validation Summary - Agent: {agent_type}, Attempt: {attempt} | "
        f"Total: {validation['total_test_tasks']} | "
        f"Successful: {validation['num_successful']} ({validation['success_rate']:.1f}%) | "
        f"Errored: {validation['num_errored']} ({validation['error_rate']:.1f}%) | "
        f"Missing: {validation['num_missing']} ({validation['missing_rate']:.1f}%) | "
        f"Duplicates: {len(duplicates)}"
    )
    if validation['missing_task_ids']:
        logger.error(f"CRITICAL: {len(validation['missing_task_ids'])} missing tasks - cannot create valid submission")
    if validation['errored_task_ids']:
        logger.warning(f"WARNING: {len(validation['errored_task_ids'])} tasks completed with errors or no answer")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare GAIA test submission file from MLflow traces"
    )
    parser.add_argument(
        "--agent_type",
        type=str,
        required=True,
        choices=["custom", "exo-default", "exo-unoptimized", "exo-distilled", "vanilla"],
        help="Agent type to prepare submission for"
    )
    parser.add_argument(
        "--attempt",
        type=int,
        required=True,
        help="Attempt number"
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {EXPERIMENT_NAME})"
    )
    parser.add_argument(
        "--run_ids",
        type=str,
        nargs="+",
        help="Optional list of MLflow run IDs to filter results by"
    )
    parser.add_argument(
        "--fill-missing",
        action="store_true",
        help="Fill missing tasks with empty string answers instead of failing"
    )
    
    args = parser.parse_args()
    
    # Set up logging
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = f"/app/data/logs/gaia/prepare_test_submission_{timestamp}.log"
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    setup_logging(log_file)
    
    logger.info(f"Preparing test submission for agent_type={args.agent_type}, attempt={args.attempt}")
    if args.run_ids:
        logger.info(f"Filtering by run_ids: {args.run_ids}")
    
    # Load test dataset
    logger.info("Loading test dataset...")
    test_df = load_dataset(split="test")
    
    test_task_ids = test_df['task_id'].tolist()
    logger.info(f"Loaded {len(test_task_ids)} tasks from test set")
    
    # Get all task results from MLflow
    logger.info("Loading task results from MLflow...")
    trace_data_list = get_all_task_results_for_eval(
        experiment_name=args.experiment_name,
        agent_type=args.agent_type,
        attempt=args.attempt,
        kind='test',
        max_results=10000,
        run_ids=args.run_ids,
    )
    
    logger.info(f"Found {len(trace_data_list)} traces")
    
    if len(trace_data_list) == 0:
        logger.error("No traces found. Cannot create submission file.")
        sys.exit(1)
    
    # Deduplicate by task_id
    logger.info("Deduplicating task results...")
    results, duplicates = deduplicate_task_results(trace_data_list)
    logger.info(f"Deduplicated to {len(results)} unique tasks")
    
    # Inject answer for fake question "0-0-0-0-0" if not present
    if "0-0-0-0-0" in test_task_ids and "0-0-0-0-0" not in results:
        logger.info("Injecting answer 'ok' for fake question task_id='0-0-0-0-0'")
        results["0-0-0-0-0"] = {
            'task_id': "0-0-0-0-0",
            'answer': "ok",
            'task_status': 'completed',
            'timestamp': None,
        }
    
    # Validate YOUR ANSWERS/SUBMISSION
    logger.info("Validating submission answers...")
    validation = validate_submission_answers(results, test_df)
    
    # Print validation report
    print_validation_report(validation, duplicates, args.agent_type, args.attempt)
    
    # Check for missing tasks - NONE should be missing at this point
    if validation['missing_task_ids']:
        if args.fill_missing:
            # Fill missing tasks with empty string answers
            num_missing = len(validation['missing_task_ids'])
            print(f"\n{'='*60}")
            print(f"=== 🔧 FILLING MISSING TASKS ===")
            print(f"{'='*60}")
            print(f"INFO: Filling {num_missing} missing task(s) with empty string answers (\"\"):")
            logger.warning(f"FILL-MISSING MODE: Filling {num_missing} missing task(s) with empty string answers")
            
            for task_id in validation['missing_task_ids']:
                results[task_id] = {
                    'task_id': task_id,
                    'answer': "",
                    'task_status': 'filled_missing',
                    'timestamp': None,
                }
                print(f"  🔧 {task_id}")
                logger.warning(f"Filled missing task with empty answer: {task_id}")
            
            print(f"{'='*60}\n")
            logger.warning(f"Total {num_missing} missing tasks filled with empty answers")
        else:
            print(f"\n{'='*60}")
            print(f"=== ❌ CANNOT CREATE SUBMISSION ❌ ===")
            print(f"{'='*60}")
            print(f"ERROR: {len(validation['missing_task_ids'])} task(s) are missing from results.")
            print(f"Please run these tasks before creating a submission.")
            print(f"Or use --fill-missing flag to fill them with empty string answers.")
            print(f"{'='*60}\n")
            logger.error(f"Aborting submission creation: {len(validation['missing_task_ids'])} tasks missing")
            sys.exit(1)
    
    # Write JSONL submission file
    output_path = f"/app/data/gaia/test_submissions/{args.agent_type}_attempt_{args.attempt}.jsonl"
    logger.info(f"Writing submission file to {output_path}...")
    
    try:
        written_count = write_jsonl_submission(results, output_path, test_task_ids)
    except ValueError as e:
        print(f"\n{'='*60}")
        print(f"=== ❌ SUBMISSION CREATION FAILED ❌ ===")
        print(f"{'='*60}")
        print(f"ERROR: {e}")
        print(f"{'='*60}\n")
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print(f"=== Submission File Created ===")
    print(f"Path: {output_path}")
    print(f"Entries written: {written_count}")
    print(f"Log file: {log_file}")
    print(f"{'='*60}\n")
    
    logger.info("Preparation complete")


if __name__ == "__main__":
    main()

