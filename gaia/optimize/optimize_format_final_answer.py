"""
Optimize FormatFinalAnswerModule using DSPy GEPA.

This script loads training examples from gaia/examples/data/format_final_answer.json
and uses GEPA to optimize the FormatFinalAnswerModule.

Usage:
    # Basic optimization
    python -m gaia.optimize.optimize_format_final_answer \
        --max-full-evals 3
    python -m gaia.optimize.optimize_format_final_answer \
        --auto heavy


"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List

import dspy
import mlflow

from dspy.teleprompt import GEPA, BootstrapFewShotWithRandomSearch
from exo.constants.mlflow import EXPERIMENT_NAME
from exo.dspy_modules.format_final_answer_module import FormatFinalAnswerModule
from exo.model_utils import get_default_lm, MULTIMODAL_LM_MODEL, get_gepa_reflection_lm
from exo.utils.dspy_utils.fs import COMPILED_MODULES_DIR
from gaia.metrics.format_final_answer_metric import gaia_metric_with_feedback, format_final_answer_metric


logger = logging.getLogger(__name__)

# BASE_MODULE_PATH = "/app/exo/dspy_modules/compiled/format_final_answer/2025-10-22_17-17-15.json"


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
    """Main optimization function."""
    parser = argparse.ArgumentParser(description="Optimize FormatFinalAnswerModule using GEPA")
    parser.add_argument(
        '--trainset-path',
        type=str,
        default='/app/gaia/examples/data/format_final_answer/train.json',
        help='Path to train set JSON file'
    )
    parser.add_argument(
        '--valset-path',
        type=str,
        default='/app/gaia/examples/data/format_final_answer/val.json',
        help='Path to validation set JSON file'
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
        help='Number of threads for GEPA (default: 10)'
    )
    parser.add_argument(
        '--auto',
        type=str,
        choices=['light', 'medium', 'heavy'],
        help='Auto mode to use'
    )
    parser.add_argument(
        '--max-metric-calls',
        type=int,
        help='Maximum number of metric calls'
    )
    parser.add_argument(
        '--max-full-evals',
        type=int,
        help='Maximum number of full evaluations'
    )
    parser.add_argument(
        '--reflection-minibatch-size',
        type=int,
        default=3,
        help='Reflection minibatch size (default: 3)'
    )
    
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"FORMAT_FINAL_ANSWER_{timestamp}"
    
    log_dir = f"/app/data/logs/gaia/optimize/format_final_answer/{run_name}"
    os.makedirs(log_dir, exist_ok=True)
    
    # Create explicit handlers so we can reuse the file handler for DSPy
    file_handler = logging.FileHandler(f"{log_dir}/logs.log")
    stream_handler = logging.StreamHandler(sys.stdout)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - [%(threadName)s] %(name)s: %(message)s',
        handlers=[
            file_handler,
            stream_handler,
        ]
    )
    
    # Attach our FileHandler to DSPy's logger so its logs also go to our file
    dspy_logger = logging.getLogger("dspy")
    if file_handler not in dspy_logger.handlers:
        dspy_logger.addHandler(file_handler)
    
    logger.info(f"Starting optimization: {run_name}")
    logger.info(f"Args: \n{json.dumps(vars(args), indent=2, default=str)}")
    
    # Load examples
    trainset = load_examples_from_json(args.trainset_path)
    valset = load_examples_from_json(args.valset_path)
    
    if len(trainset) == 0 or len(valset) == 0:
        logger.error("No examples loaded. Exiting.")
        return
    
    
    logger.info(f"Training examples: {len(trainset)}")
    logger.info(f"Validation examples: {len(valset)}")
    
    # Configure DSPy
    dspy.configure(lm=get_default_lm())
    
    # Setup MLflow
    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.dspy.autolog(  # type: ignore - mlflow lazy loads dspy
        log_compiles=True,
        log_traces_from_compile=True,
    )
    
    # Create GEPA optimizer
    # reflection_lm = get_gepa_reflection_lm()
    
    # disable track_best_outputs as workaround for Exception during optimization: Can't pickle StringSignature(question, raw_answer -> reasoning, formatted_answer            
    # https://github.com/stanfordnlp/dspy/issues/8906
    # gepa = GEPA(
    #     metric=gaia_metric_with_feedback,
    #     auto=args.auto,
    #     max_metric_calls=args.max_metric_calls,
    #     max_full_evals=args.max_full_evals,
    #     reflection_lm=reflection_lm,
    #     log_dir=log_dir,
    #     track_stats=True,
    #     track_best_outputs=False,  # Disabled: Prediction objects contain unpicklable signatures from with_instructions
    #     num_threads=args.num_threads,
    #     reflection_minibatch_size=args.reflection_minibatch_size,
    # )


    optimizer = BootstrapFewShotWithRandomSearch(
        metric=format_final_answer_metric,
        max_labeled_demos=4,
        max_bootstrapped_demos=4,
        num_threads=args.num_threads,
    )
    optimizer_name = "BootstrapFewShotWithRandomSearch"
    
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            # "optimizer": "GEPA",
            "optimizer": optimizer_name,
            "lm_model": dspy.settings.lm.model,
            # "reflection_lm_model": reflection_lm.model,
            **{f"args_{k}": str(v) for k, v in vars(args).items()},
        })
        mlflow.set_tag("kind", "optimize")
        mlflow.set_tag("module", "format_final_answer")
        
        try:
            module = FormatFinalAnswerModule()
            # logger.info(f"LOADING FORMAT FINAL ANSWER MODULE FROM {BASE_MODULE_PATH}")
            # module.load(BASE_MODULE_PATH)
            
            logger.info(f"Running optimization with {optimizer_name}...")
            # optimized_module = gepa.compile(
            #     student=module,
            #     trainset=trainset,
            #     valset=valset,
            # )
            optimized_module = optimizer.compile(
                student=module,
                trainset=trainset,
                valset=valset,
            )
            
            save_dir = os.path.join(COMPILED_MODULES_DIR, "format_final_answer")
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{timestamp}.json")
            optimized_module.save(save_path)
            
            logger.info(f"Optimized module saved to {save_path}")
            
        except Exception as e:
            logger.exception(f"Optimization failed: {e}")
            mlflow.set_tag("status", "failed")
            raise


if __name__ == "__main__":
    main()

