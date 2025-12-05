"""
Simple evaluation script for FormatFinalAnswerModule.

This script loads examples from JSON and evaluates the FormatFinalAnswerModule
using DSPy's Evaluate.

Usage:
    # Evaluate with default task agent module
    python -m gaia.evaluate_final_answer_module --module-path default
    
    # Evaluate with base module (load nothing)
    python -m gaia.evaluate_final_answer_module --module-path base
    
    # Evaluate on train set with default module
    python -m gaia.evaluate_final_answer_module --split train --module-path default
    
    # Evaluate with specific task agent compiled module
    python -m gaia.evaluate_final_answer_module \
        --module-path /app/exo/dspy_modules/compiled/task_agent/2025-11-07_11-08-50-distilled.json
    
    # Evaluate with specific format_final_answer compiled module
    python -m gaia.evaluate_final_answer_module \
        --module-path /app/exo/dspy_modules/compiled/format_final_answer/2025-10-22_17-17-15.json
    
    # Evaluate subset
    python -m gaia.evaluate_final_answer_module --module-path default --num-samples 10 --random-state 42
"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import List

import dspy
import mlflow
from dspy.evaluate import Evaluate

from exo.constants.mlflow import EXPERIMENT_NAME
from exo.dspy_modules.format_final_answer_module import FormatFinalAnswerModule
from exo.dspy_modules.task_agent_module import TaskAgentModule
from exo.model_utils import get_default_lm
from gaia.metrics.format_final_answer_metric import format_final_answer_metric


logger = logging.getLogger(__name__)


def load_module_from_path(module_path: str) -> FormatFinalAnswerModule:
    """
    Load FormatFinalAnswerModule based on module_path specification.
    
    Args:
        module_path: Module specification. Supported values:
            - 'default': Load TaskAgentModule.load_default() then extract format_final_answer_module
            - 'base': Load base FormatFinalAnswerModule without any compiled weights
            - Path containing 'task_agent': Load TaskAgentModule from path, extract format_final_answer_module
            - Path containing 'format_final_answer': Load FormatFinalAnswerModule directly from path
    
    Returns:
        FormatFinalAnswerModule instance.
        
    Raises:
        ValueError: If module_path is not a recognized value.
    """
    if module_path == 'default':
        logger.info("Loading TaskAgentModule.load_default() and extracting format_final_answer_module")
        task_agent = TaskAgentModule.load_default()
        return task_agent.format_final_answer_module
    
    elif module_path == 'base':
        logger.info("Loading base FormatFinalAnswerModule")
        return FormatFinalAnswerModule()
    
    elif 'task_agent' in module_path:
        logger.info(f"Loading TaskAgentModule from {module_path} and extracting format_final_answer_module")
        task_agent = TaskAgentModule()
        task_agent.load(module_path)
        return task_agent.format_final_answer_module
    
    elif 'format_final_answer' in module_path:
        logger.info(f"Loading FormatFinalAnswerModule directly from {module_path}")
        module = FormatFinalAnswerModule()
        module.load(module_path)
        return module
    
    else:
        raise ValueError(
            f"Unexpected module_path value: {module_path}. "
            f"Supported values: 'default', 'base', or paths containing 'task_agent' or 'format_final_answer'"
        )


def load_examples_from_json(json_path: str) -> List[dspy.Example]:
    """
    Load examples from JSON file.
    
    Args:
        json_path: Path to JSON file containing examples.
        
    Returns:
        List of dspy.Example objects.
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Examples file not found: {json_path}")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    examples = []
    for item in data:
        example = dspy.Example(
            question=item['question'],
            raw_answer=item['raw_answer'],
            answer=item['answer'],
        ).with_inputs('question', 'raw_answer')
        examples.append(example)
    
    logger.info(f"Loaded {len(examples)} examples from {json_path}")
    return examples


def main() -> None:
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate FormatFinalAnswerModule")
    parser.add_argument(
        '--split',
        type=str,
        choices=['train', 'val'],
        default='val',
        help='Dataset split to evaluate (default: val)'
    )
    parser.add_argument(
        '--dataset-dir',
        type=str,
        default='/app/gaia/examples/data/format_final_answer',
        help='Directory containing train.json and val.json'
    )
    parser.add_argument(
        '--module-path',
        type=str,
        required=True,
        help=(
            'Module specification. Supported values: '
            '"default" (TaskAgentModule.load_default()), '
            '"base" (base FormatFinalAnswerModule), '
            'path containing "task_agent" (load TaskAgentModule from path), '
            'path containing "format_final_answer" (load FormatFinalAnswerModule from path)'
        )
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        help='Number of samples to evaluate (optional, uses all if not provided)'
    )
    parser.add_argument(
        '--random-state',
        type=int,
        default=42,
        help='Random state for sampling (default: 42)'
    )
    parser.add_argument(
        '--num-threads',
        type=int,
        default=10,
        help='Number of threads (default: 10)'
    )
    
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"FORMAT_FINAL_ANSWER_EVAL_{timestamp}"
    
    log_dir = f"/app/data/logs/gaia/evaluate"
    os.makedirs(log_dir, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(name)s: %(message)s',
        handlers=[
            logging.FileHandler(f"{log_dir}/{run_name}.log"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger.info(f"Starting evaluation: {run_name}")
    logger.info(f"Args: \n{json.dumps(vars(args), indent=2, default=str)}")
    
    # Load examples
    json_path = os.path.join(args.dataset_dir, f"{args.split}.json")
    examples = load_examples_from_json(json_path)
    
    if len(examples) == 0:
        logger.error("No examples loaded. Exiting.")
        return
    
    # Sample if requested
    if args.num_samples and args.num_samples < len(examples):
        import random
        random.seed(args.random_state)
        examples = random.sample(examples, args.num_samples)
        logger.info(f"Sampled {len(examples)} examples")
    
    logger.info(f"Evaluating {len(examples)} examples")
    
    # Configure DSPy
    dspy.configure(lm=get_default_lm())
    
    # Setup MLflow
    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.dspy.autolog(  # type: ignore - mlflow lazy loads dspy
        log_evals=True,
        log_traces_from_eval=True,
    )
    
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "split": args.split,
            "num_samples": args.num_samples,
            "random_state": args.random_state,
            "num_threads": args.num_threads,
            "lm_model": dspy.settings.lm.model,
            "module_path": args.module_path,
        })
        mlflow.set_tag("kind", "eval")
        mlflow.set_tag("module", "format_final_answer")
        
        try:
            # Load module
            module = load_module_from_path(args.module_path)
            
            # Evaluate
            evaluator = Evaluate(
                devset=examples,
                metric=format_final_answer_metric,
                num_threads=args.num_threads,
                display_progress=True,
                provide_traceback=True,
            )
            
            logger.info("Running evaluation...")
            score = evaluator(module)
            
            logger.info(f"Score: {score}")
            
        except Exception as e:
            logger.exception(f"Evaluation failed: {e}")
            mlflow.set_tag("status", "failed")
            raise


if __name__ == "__main__":
    main()

