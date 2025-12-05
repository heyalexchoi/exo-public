#!/usr/bin/env python3
"""
Analyze answers from MLflow traces in the 'gaia-dspy' experiment.

Usage:
    # Full mode (task_id-based analysis)
    python -m scripts.analyze_answers --mode full --days 7
    
    # Format final answer mode (question-based optimization analysis)
    python -m scripts.analyze_answers --mode format_final_answer --hours 24

This script supports two modes:
- 'full': Groups traces by task_id and compares against GAIA validation dataset
- 'format_final_answer': Groups traces by question and compares against format_final_answer examples

Time filtering can be done by --days or --hours (hours takes precedence).
"""

import argparse
import logging
import sys
import os
from typing import Dict, List, Any, Optional, Callable
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import pandas as pd

from exo.constants.mlflow import EXPERIMENT_NAME
from exo.utils.mlflow_utils.trace_loader import (
    get_trace_data_by_experiment,
    get_trace_data_for_final_answer_format,
    group_traces_by_task_id,
    group_traces_by_question,
)
from gaia.dataset.loader import load_dataset
from gaia.scorer import question_scorer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@contextmanager
def suppress_stdout():
    """Context manager to suppress stdout (e.g., from question_scorer prints)."""
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout


def colorize_accuracy(accuracy: float) -> str:
    """
    Colorize accuracy value based on percentage.
    
    Args:
        accuracy: Accuracy value between 0.0 and 1.0.
        
    Returns:
        ANSI color-coded accuracy string.
    """
    # ANSI color codes
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    RESET = '\033[0m'
    
    accuracy_pct = f"{accuracy:.1%}"
    
    if accuracy == 1.0:
        return f"{GREEN}{accuracy_pct}{RESET}"
    elif accuracy == 0.0:
        return f"{RED}{accuracy_pct}{RESET}"
    else:
        return f"{YELLOW}{accuracy_pct}{RESET}"


def load_ground_truth_answers() -> Dict[str, str]:
    """
    Load ground truth answers from the GAIA validation dataset.
    
    Returns:
        Dictionary mapping task_id to ground truth answer.
    """
    from gaia.dataset.loader import prepare_examples
    
    logger.info("Loading ground truth answers from GAIA validation dataset...")
    df = load_dataset(split='validation')
    
    # Use prepare_examples to handle blacklist and answer overrides consistently
    examples = prepare_examples(df)
    
    # Create mapping of task_id to answer
    ground_truth = {example.task_id: example.answer for example in examples}
    
    logger.info(f"Loaded {len(ground_truth)} ground truth answers")
    return ground_truth


def load_format_final_answer_ground_truth() -> Dict[str, str]:
    """
    Load ground truth answers from format_final_answer example files.
    
    Returns:
        Dictionary mapping question to ground truth answer.
    """
    import json
    
    logger.info("Loading ground truth answers from format_final_answer examples...")
    ground_truth = {}
    
    # Load training examples
    train_path = "/app/gaia/examples/data/format_final_answer/train.json"
    try:
        with open(train_path, 'r') as f:
            train_data = json.load(f)
            for item in train_data:
                question = item.get('question')
                answer = item.get('answer')
                if question and answer:
                    ground_truth[question] = str(answer)
        logger.info(f"Loaded {len(ground_truth)} ground truth answers from train.json")
    except Exception as e:
        logger.error(f"Error loading train.json: {e}")
    
    # Load validation examples
    val_path = "/app/gaia/examples/data/format_final_answer/val.json"
    try:
        with open(val_path, 'r') as f:
            val_data = json.load(f)
            for item in val_data:
                question = item.get('question')
                answer = item.get('answer')
                if question and answer:
                    ground_truth[question] = str(answer)
        logger.info(f"Total {len(ground_truth)} ground truth answers (train + val)")
    except Exception as e:
        logger.error(f"Error loading val.json: {e}")
    
    return ground_truth


def analyze_answers(
    group_key: str,
    group_key_value: str,
    trace_data_list: List[Dict[str, Any]],
    ground_truth: str,
) -> Dict[str, Any]:
    """
    Analyze answers for a single group (task or question).
    
    Args:
        group_key: Name of the grouping key ('task_id' or 'question').
        group_key_value: Value of the grouping key (specific task_id or question).
        trace_data_list: List of trace data dictionaries with answers.
        ground_truth: Ground truth answer for this group.
        
    Returns:
        Dictionary with analysis results.
    """
    # Extract all answers
    answers = [td['answer'] for td in trace_data_list if td.get('answer')]
    
    # Count unique answers
    answer_counts = Counter(answers)
    
    # Score each unique answer (suppress verbose output from question_scorer)
    answer_scores = {}
    correct_count = 0
    for answer in answer_counts.keys():
        with suppress_stdout():
            is_correct = question_scorer(model_answer=answer, ground_truth=ground_truth)
        answer_scores[answer] = is_correct
        if is_correct:
            correct_count += answer_counts[answer]
    
    total_count = len(answers)
    accuracy = correct_count / total_count if total_count > 0 else 0.0
    
    return {
        'group_key': group_key,
        'group_key_value': group_key_value,
        'ground_truth': ground_truth,
        'answer_counts': answer_counts,
        'answer_scores': answer_scores,
        'correct_count': correct_count,
        'total_count': total_count,
        'accuracy': accuracy,
    }


def print_analysis_results(results: List[Dict[str, Any]], mode: str) -> None:
    """
    Print analysis results in a formatted way.
    
    Args:
        results: List of analysis result dictionaries.
        mode: Analysis mode ('full' or 'format_final_answer').
    """
    # Sort by group_key_value
    results_sorted = sorted(results, key=lambda r: r['group_key_value'])
    
    print("\n" + "=" * 80)
    if mode == 'full':
        print("GAIA Answer Analysis - MLflow Traces from 'gaia-dspy' Experiment")
    else:
        print("Format Final Answer Analysis - MLflow Traces from 'gaia-dspy' Experiment")
    print("=" * 80 + "\n")
    
    for result in results_sorted:
        group_key = result['group_key']
        group_key_value = result['group_key_value']
        ground_truth = result['ground_truth']
        answer_counts = result['answer_counts']
        answer_scores = result['answer_scores']
        correct_count = result['correct_count']
        total_count = result['total_count']
        accuracy = result['accuracy']
        
        # Display group identifier
        if group_key == 'task_id':
            print(f"Task ID: {group_key_value}")
        elif group_key == 'question':
            # Truncate long questions for display
            display_question = group_key_value if len(group_key_value) <= 100 else group_key_value[:97] + "..."
            print(f"Question: \"{display_question}\"")
        else:
            print(f"{group_key}: {group_key_value}")
            
        print(f"Ground Truth: \"{ground_truth}\"")
        print(f"Unique Answers ({len(answer_counts)}):")
        
        # Sort answers by count (descending)
        for answer, count in answer_counts.most_common():
            is_correct = answer_scores.get(answer, False)
            check_mark = "✓" if is_correct else "✗"
            print(f"  - \"{answer}\" (count: {count}, correct: {check_mark})")
        
        print(f"Accuracy: {correct_count}/{total_count} ({colorize_accuracy(accuracy)})")
        print("-" * 80 + "\n")
    
    # Print summary statistics
    print("=" * 80)
    print("Summary Statistics")
    print("=" * 80)
    total_items = len(results)
    items_with_correct = sum(1 for r in results if r['correct_count'] > 0)
    items_fully_correct = sum(1 for r in results if r['accuracy'] == 1.0)
    items_partially_correct = sum(1 for r in results if 0 < r['accuracy'] < 1.0)
    items_all_wrong = sum(1 for r in results if r['accuracy'] == 0.0)
    
    item_label = "tasks" if mode == 'full' else "questions"
    print(f"Total {item_label} analyzed: {total_items}")
    print(f"{item_label.capitalize()} with at least one correct answer: {items_with_correct} ({colorize_accuracy(items_with_correct/total_items)})")
    print(f"{item_label.capitalize()} with all correct answers: {items_fully_correct} ({colorize_accuracy(items_fully_correct/total_items)})")
    print(f"{item_label.capitalize()} with partial correct answers: {items_partially_correct} ({colorize_accuracy(items_partially_correct/total_items)})")
    print(f"{item_label.capitalize()} with no correct answers: {items_all_wrong} ({colorize_accuracy(items_all_wrong/total_items)})")
    print("=" * 80 + "\n")


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.
    
    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Analyze answers from MLflow traces in the GAIA experiment"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=['full', 'format_final_answer'],
        default='full',
        help="Analysis mode: 'full' for task_id-based analysis, 'format_final_answer' for question-based optimization analysis (default: full)"
    )
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Only analyze traces from the last N days. If not specified, analyzes all traces."
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=None,
        help="Only analyze traces from the last N hours. Takes precedence over --days if both specified."
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=5000,
        help="Maximum number of traces to retrieve (default: 5000)"
    )
    return parser.parse_args()


def calculate_start_timestamp(days: Optional[int], hours: Optional[int]) -> Optional[int]:
    """
    Calculate start timestamp in milliseconds from days or hours ago.
    
    Args:
        days: Number of days to look back. None means no filter.
        hours: Number of hours to look back. Takes precedence over days.
        
    Returns:
        Timestamp in milliseconds, or None if both days and hours are None.
    """
    # Hours takes precedence over days
    if hours is not None:
        delta = timedelta(hours=hours)
        time_description = f"{hours} hours"
    elif days is not None:
        delta = timedelta(days=days)
        time_description = f"{days} days"
    else:
        raise ValueError("Either days or hours must be specified")
    
    start_datetime = datetime.now(timezone.utc) - delta
    start_timestamp_ms = int(start_datetime.timestamp() * 1000)
    logger.info(f"Filtering to traces from last {time_description} (since {start_datetime.isoformat()})")
    return start_timestamp_ms


def _run_analysis(
    trace_data_list: List[Dict[str, Any]],
    group_fn: Callable[[List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]],
    ground_truth_loader: Callable[[], Dict[str, str]],
    group_key: str,
    item_label: str,
) -> List[Dict[str, Any]]:
    """
    Run analysis on grouped trace data.
    
    Args:
        trace_data_list: List of trace data dictionaries.
        group_fn: Function to group traces (e.g., group_traces_by_task_id).
        ground_truth_loader: Function to load ground truth answers.
        group_key: Key name for grouping ('task_id' or 'question').
        item_label: Label for logging (e.g., 'tasks' or 'questions').
        
    Returns:
        List of analysis results.
    """
    # Group traces
    grouped_traces = group_fn(trace_data_list)
    logger.info(f"Found traces for {len(grouped_traces)} unique {item_label}")
    
    # Load ground truth answers
    ground_truth_answers = ground_truth_loader()
    
    # Analyze each group
    results = []
    items_without_ground_truth = []
    
    for group_value, group_trace_list in grouped_traces.items():
        ground_truth = ground_truth_answers.get(group_value)
        if not ground_truth:
            # Truncate long values (like questions) for logging
            display_value = group_value if len(str(group_value)) <= 50 else str(group_value)[:50] + "..."
            logger.warning(f"No ground truth found for {group_key}: {display_value}, skipping")
            items_without_ground_truth.append(group_value)
            continue
        
        result = analyze_answers(group_key, group_value, group_trace_list, ground_truth)
        results.append(result)
    
    # Log items without ground truth
    if items_without_ground_truth:
        if len(items_without_ground_truth) <= 5:
            logger.warning(f"Skipped {len(items_without_ground_truth)} {item_label} without ground truth")
        else:
            logger.warning(
                f"Skipped {len(items_without_ground_truth)} {item_label} without ground truth: "
                f"{items_without_ground_truth[:5]}..."
            )
    
    return results


def main() -> None:
    """Main function to run the analysis."""
    args = parse_args()
    
    logger.info(f"Starting {args.mode} analysis of traces from '{EXPERIMENT_NAME}' experiment")
    
    # Calculate start timestamp if time filter is specified
    start_timestamp_ms = calculate_start_timestamp(args.days, args.hours)
    
    if args.mode == 'full':
        # Full mode: task_id-based analysis
        # include_spans=False drastically reduces HTTP requests by using trace metadata
        # and avoids connection pool crashes - allows handling large max_results
        trace_data_list = get_trace_data_by_experiment(
            EXPERIMENT_NAME,
            max_results=args.max_results,
            include_spans=False,
            start_timestamp_ms=start_timestamp_ms,
        )
        if not trace_data_list:
            logger.error("No trace data found in experiment. Exiting.")
            return
        
        results = _run_analysis(
            trace_data_list=trace_data_list,
            group_fn=group_traces_by_task_id,
            ground_truth_loader=load_ground_truth_answers,
            group_key='task_id',
            item_label='tasks',
        )
    
    elif args.mode == 'format_final_answer':
        # Format final answer mode: question-based analysis
        trace_data_list = get_trace_data_for_final_answer_format(
            EXPERIMENT_NAME,
            max_results=args.max_results,
            start_timestamp_ms=start_timestamp_ms,
        )
        if not trace_data_list:
            logger.error("No trace data found for format_final_answer. Exiting.")
            return
        
        results = _run_analysis(
            trace_data_list=trace_data_list,
            group_fn=group_traces_by_question,
            ground_truth_loader=load_format_final_answer_ground_truth,
            group_key='question',
            item_label='questions',
        )
    
    else:
        logger.error(f"Unknown mode: {args.mode}")
        return
    
    # Print results
    if results:
        print_analysis_results(results, args.mode)
    else:
        logger.error("No results to display")


if __name__ == "__main__":
    main()




