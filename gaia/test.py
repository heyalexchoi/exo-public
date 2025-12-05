"""
Generate predictions for GAIA test set (no ground truth available).

This script mirrors the structure of gaia.evaluate but generates predictions
without evaluation since test set doesn't contain ground truth answers.

there are 300 test questions. there is 1 spam/placeholder task at row 300 (301st item).

Usage examples:

# test vanilla
python -m gaia.test --agent_type vanilla --num_threads 1 --attempt 1 --resume

# test exo-unoptimized
python -m gaia.test --agent_type exo-unoptimized --num_threads 1 --attempt 1 --resume

# test exo-distilled
python -m gaia.test --agent_type exo-distilled --num_threads 1 --attempt 1 --resume

"""
# Apply parallelizer patch to prevent straggler re-runs
from exo.utils.dspy_utils.parallelizer_patch import apply_parallel_executor_monkeypatch
apply_parallel_executor_monkeypatch(timeout=0, straggler_limit=0)

# Disable DSPy logging exceptions when stderr closed
import logging
logging.raiseExceptions = False

import argparse
import sys
import mlflow
from exo.constants.mlflow import EXPERIMENT_NAME
import dspy
from typing import cast, List, Tuple, Any, Optional
from datetime import datetime
from dspy.utils.parallelizer import ParallelExecutor
from gaia.dataset.loader import load_dataset, filter_by_level, prepare_examples
from exo.dspy_modules.task_agent_module import TaskAgentModule
from exo.dspy_modules.vanilla_react_module import VanillaReActModule
from exo.utils.mlflow_utils.trace_loader import list_terminal_task_ids_for_eval
from exo.model_utils import get_default_lm, MULTIMODAL_LM_MODEL

import json
import pandas as pd

logger = logging.getLogger(__name__)


def generate_test_predictions(
    module: dspy.Module,
    test_examples: List[dspy.Example],
    num_threads: int = 10,
    display_progress: bool = True,
    max_errors: int | None = None,
    provide_traceback: bool | None = None,
) -> List[Tuple[dspy.Example, Optional[dspy.Prediction]]]:
    """
    Generate predictions for test set without evaluation.
    
    Args:
        module: DSPy module to generate predictions with.
        test_examples: List of test examples (without ground truth answers).
        num_threads: Number of threads for parallel prediction.
        display_progress: Whether to display progress bar.
        max_errors: Maximum number of errors before stopping.
        provide_traceback: Whether to provide traceback on errors.
        
    Returns:
        List of (example, prediction) tuples.
    """
    def predict_item(example: dspy.Example) -> dspy.Prediction:
        """Generate prediction for a single example."""
        prediction = module(**example.inputs())
        return prediction
    
    executor = ParallelExecutor(
        num_threads=num_threads,
        disable_progress_bar=not display_progress,
        max_errors=(max_errors if max_errors is not None else dspy.settings.max_errors),
        provide_traceback=provide_traceback,
        compare_results=False,
    )
    
    # ParallelExecutor.execute returns list where items are either predictions or None (on failure)
    # Type checker incorrectly infers list[None] due to missing annotations in DSPy
    results = cast(List[Optional[dspy.Prediction]], executor.execute(predict_item, test_examples))
    assert len(test_examples) == len(results)
    
    # Pair examples with predictions (None if prediction failed)
    paired_results = list(zip(test_examples, results, strict=False))
    
    # Count successes and failures
    successes = sum(1 for _, pred in paired_results if pred is not None)
    failures = len(paired_results) - successes
    
    logger.info(f"Predictions generated: {successes} successful, {failures} failed")
    
    return paired_results


def save_predictions(
    results: List[Tuple[dspy.Example, Optional[dspy.Prediction]]],
    output_file: str,
) -> None:
    """
    Save predictions to JSON file in submission format.
    
    Args:
        results: List of (example, prediction) tuples.
        output_file: Path to output JSON file.
    """
    predictions = []
    for example, pred in results:
        prediction_data = {
            'task_id': example.task_id,
            'model_answer': pred.answer if pred and hasattr(pred, 'answer') else "",
        }
        predictions.append(prediction_data)
    
    with open(output_file, 'w') as f:
        json.dump(predictions, f, indent=2)
    
    logger.info(f"Saved {len(predictions)} predictions to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate predictions for GAIA test set")
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3], help="Difficulty levels to include")
    parser.add_argument("--num_samples", type=int, help="Number of samples to use")
    parser.add_argument("--random_state", type=int, default=42, help="Random state for sampling")
    parser.add_argument("--num_threads", type=int, default=10, help="Number of threads to use")
    parser.add_argument("--agent_type", type=str, default="exo-default", 
                        choices=["exo-default", "exo-unoptimized", "vanilla", "exo-distilled"],
                        help="Agent type to use: 'exo-default' for optimized TaskAgentModule, 'exo-unoptimized' for unoptimized TaskAgentModule, 'vanilla' for VanillaReActModule")
    parser.add_argument("--attempt", type=int, default=1, help="Optional attempt number for run tagging")
    parser.add_argument("--resume", action="store_true", default=False,
                        help="Resume by skipping tasks that already have terminal status (completed or failed)")
    parser.add_argument("--output", type=str, help="Output file path for predictions (default: auto-generated)")
    
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    # Include agent type in run name
    if args.agent_type == "vanilla":
        agent_suffix = "_vanilla"
    elif args.agent_type == "exo-unoptimized":
        agent_suffix = "_exo-unoptimized"
    elif args.agent_type == "exo-distilled":
        agent_suffix = "_exo-distilled"
    else:
        agent_suffix = "_exo-default"
    
    run_name = f"GAIA_TEST{agent_suffix}_{timestamp}"
    
    # Default output path if not specified
    if args.output is None:
        args.output = f"/app/data/predictions/gaia_test_{args.agent_type}_{timestamp}.json"
    
    # Ensure directories exist
    import os
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    os.makedirs("/app/data/logs/gaia/test", exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f"/app/data/logs/gaia/test/{run_name}.log"),
            logging.StreamHandler(sys.stdout)
        ]
    )

    logger.info(f"Args: \n{json.dumps(vars(args), indent=2, default=str)}")
    
    # Load test data
    logger.info("Loading GAIA test split...")
    df = load_dataset(split="test")
    # Filter out rows with task_id == "0-0-0-0-0" (spam/placeholder in GAIA test set)
    df = cast(pd.DataFrame, df[df['task_id'] != "0-0-0-0-0"])
    df = filter_by_level(df, args.levels)
    
    # Apply sampling if specified (for testing/debugging)
    if args.num_samples:
        df = df.sample(n=args.num_samples, random_state=args.random_state)
        logger.info(f"Sampled {len(df)} tasks with random_state={args.random_state}")
    
    # Apply resume filtering after sampling to skip already-completed tasks
    if args.resume:
        logger.info(f"Resume mode enabled: fetching terminal task_ids for agent_type='{args.agent_type}', attempt={args.attempt}")
        terminal_task_ids = list_terminal_task_ids_for_eval(
            experiment_name=EXPERIMENT_NAME,
            agent_type=args.agent_type,
            attempt=args.attempt,
            kind='test',
        )
        
        if terminal_task_ids:
            initial_count = len(df)
            df = df[~df['task_id'].isin(list(terminal_task_ids))]
            df = cast(pd.DataFrame, df)
            filtered_count = initial_count - len(df)
            logger.info(f"Filtered out {filtered_count} tasks with terminal status (completed or failed)")
            logger.info(f"Remaining tasks to process: {len(df)}")
        else:
            logger.info("No terminal task_ids found, proceeding with all tasks")
    
    logger.info(f"Generating predictions for {len(df)} questions")
    level_dist = df['Level'].value_counts().sort_index()
    for level, count in level_dist.items():
        logger.info(f"  Level {level}: {count}")
    
    # Prepare examples (note: test set examples won't have ground truth answers)
    examples = prepare_examples(df)

    dspy.configure(lm=get_default_lm())

    mlflow.set_experiment(EXPERIMENT_NAME)
    # Disable autolog for vanilla react to prevent OOM from quadratic memory growth
    # (each ReAct iteration logs full trajectory, causing O(n^2) memory usage)
    # vanilla react has its own explicit trace logging
    if args.agent_type != 'vanilla':
        mlflow.dspy.autolog(  # type: ignore - mlflow lazy loads dspy
            log_evals=True,
            log_traces_from_eval=True,
        )

    with mlflow.start_run(
            run_name=run_name,
            tags={
                "kind": "test",
                "attempt": str(args.attempt),
                "agent_type": args.agent_type,
            },
        ):
        
        mlflow.log_params({
            "levels": args.levels,
            "num_samples": args.num_samples,
            "random_state": args.random_state,
            "num_threads": args.num_threads,
            "lm_model": dspy.settings.lm.model,
            "multimodal_lm_model": MULTIMODAL_LM_MODEL,
            "agent_type": args.agent_type,
            "resume": args.resume,
            "output_file": args.output,
        })

        try:
            # Load appropriate module based on agent_type
            if args.agent_type == "exo-default":
                logger.info("Loading optimized TaskAgentModule (default)")
                module = TaskAgentModule.load_default()
            elif args.agent_type == "exo-unoptimized":
                logger.info("Loading unoptimized TaskAgentModule")
                module = TaskAgentModule()
            elif args.agent_type == "exo-distilled":
                logger.info("Loading distilled TaskAgentModule")
                module = TaskAgentModule.load_distilled()
            elif args.agent_type == "vanilla":
                logger.info("Loading vanilla ReAct module")
                module = VanillaReActModule()
            else:
                raise ValueError(f"Unknown agent_type: {args.agent_type}")
            
            # Generate predictions
            logger.info("Generating predictions...")
            results = generate_test_predictions(
                module=module,
                test_examples=examples,
                num_threads=args.num_threads,
                display_progress=True,
                provide_traceback=True,
            )
            
            # Save predictions to file
            save_predictions(results, args.output)
            
            # Log output file as artifact
            mlflow.log_artifact(args.output)
            
            logger.info(f"Predictions complete. Output saved to: {args.output}")
            
        except Exception as e:
            logger.exception(f"Prediction generation failed: {e}")
            mlflow.set_tag("status", "failed")
            logger.info(f"In exception handler: stderr_closed={getattr(sys.stderr, 'closed', False)}, type={type(sys.stderr)}")
            raise  # Re-raise to ensure non-zero exit code


if __name__ == "__main__":
    main()

