"""
Simple GAIA evaluation using DSPy Evaluate.

# 10 samples, level 1 val
python -m gaia.evaluate --levels 1 --splits validation --num_samples 10 --num_threads 10 --random_state 1

# run all of lvl 1 and 2, train and val
python -m gaia.evaluate --num_threads 10 --levels 1 2 --splits validation train

# test 1 sample of level 1
python -m gaia.evaluate --num_samples 1 --num_threads 1 --levels 1 --random_state 0

# test 1 sample of level 1 w/ vanilla react agent
python -m gaia.evaluate --num_samples 1 --num_threads 1 --levels 1 --random_state 0 --agent_type vanilla

# run 10 samples of level 1
python -m gaia.evaluate --levels 1 --num_samples 10 --num_threads 10

# run 10 samples of all levels
python -m gaia.evaluate --num_samples 10 --random_state 42 --num_threads 10

# run full eval with vanilla ReAct agent, 1 thread
python -m gaia.evaluate --num_threads 1 --agent_type vanilla

# resume evaluation vanilla agent by skipping already completed/failed tasks (same agent_type and attempt)
python -m gaia.evaluate --num_threads 1 --agent_type vanilla --splits validation train --attempt 1 --resume

# evaluate exo
python -m gaia.evaluate --num_threads 3 --agent_type exo-default --splits validation train --attempt 1 --resume

# mini eval exo. validation only
python -m gaia.evaluate --num_threads 1 --agent_type exo-default --splits validation --attempt 1 --num_samples 20 --random_state 1

# mini eval vanilla agent, validation only
python -m gaia.evaluate --num_threads 1 --agent_type vanilla --splits validation --attempt 2 --num_samples 25 --random_state 2 --resume

# mini eval exo-unoptimized. validation only
python -m gaia.evaluate --num_threads 1 --agent_type exo-unoptimized --splits validation --attempt 1 --num_samples 25 --random_state 2 --resume

# mini eval exo-distilled. validation only
python -m gaia.evaluate --num_threads 1 --agent_type exo-distilled --splits validation --attempt 2 --num_samples 25 --random_state 2 --resume

# mini eval exo unoptimized. validation only. deepseek v3 0324. bump to attempt 3, to avoid continuity w/ other models' runs.
python -m gaia.evaluate --num_threads 1 --agent_type exo-unoptimized --splits validation --attempt 3 --num_samples 50 --random_state 1 --model deepseek_v3_0324 --resume 

# mini eval vanilla agent. validation only. deepseek v3 0324. bump to attempt 3, to avoid continuity w/ other models' runs.
python -m gaia.evaluate --num_threads 1 --agent_type vanilla --splits validation --attempt 3 --num_samples 50 --random_state 1 --model deepseek_v3_0324 --resume 
"""
# dspy evaluate uses parallelizer which re-runs "stragglers", eg last remaining futures going over 120s timeout.
# my tasks go way over this timeout so need to get rid of this
from exo.utils.dspy_utils.parallelizer_patch import apply_parallel_executor_monkeypatch
apply_parallel_executor_monkeypatch(timeout=0, straggler_limit=0)

# TEMPORARY: Disable DSPy event logging to avoid stderr issues
# from dspy.utils.logging_utils import disable_logging
# disable_logging()
import logging
logging.raiseExceptions = False  # Try to prevent dspy logging exception when stderr closed

import argparse
import sys
import mlflow
from exo.constants.mlflow import EXPERIMENT_NAME
import dspy
from typing import cast
from dspy.evaluate import Evaluate
from datetime import datetime
from gaia.dataset.loader import get_static_train_val_split, filter_by_level, prepare_examples
from gaia.dataset.tools import filter_tasks_by_tool_combination, TOOL_CATEGORIES
from gaia.metrics.program_metric import gaia_metric
from exo.dspy_modules.task_agent_module import TaskAgentModule
from exo.dspy_modules.vanilla_react_module import VanillaReActModule
from exo.utils.mlflow_utils.trace_loader import list_terminal_task_ids_for_eval


from exo.model_utils import get_default_lm, MULTIMODAL_LM_MODEL, get_deepseek_v3_0324

import json
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description="Evaluate GAIA performance")
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3], help="Difficulty levels to include")
    parser.add_argument("--num_samples", type=int, help="Number of samples to use")
    parser.add_argument("--random_state", type=int, default=42, help="Random state")
    parser.add_argument("--num_threads", type=int, default=10, help="Number of threads to use")
    parser.add_argument("--splits", type=str, nargs="+", default=["validation"], choices=["validation", "train",], help="Splits to use")
    parser.add_argument("--tools_whitelist", type=str, nargs="+", 
                        choices=list(TOOL_CATEGORIES.keys()),
                        help="Whitelist of allowed tools (e.g., web_browser search_engine calculator)")
    parser.add_argument("--include_tools", type=str, nargs="+", 
                        choices=list(TOOL_CATEGORIES.keys()),
                        help="Tools that must be present for tasks to be included")
    parser.add_argument("--agent_type", type=str, default="exo-default", 
                        choices=["exo-default", "exo-unoptimized", "vanilla", "exo-distilled"],
                        help="Agent type to use: 'exo-default' for optimized TaskAgentModule, 'exo-unoptimized' for unoptimized TaskAgentModule, 'vanilla' for VanillaReActModule")
    parser.add_argument("--attempt", type=int, default=1, help="Optional attempt number for run tagging")
    parser.add_argument("--resume", action="store_true", default=False,
                        help="Resume evaluation by skipping tasks that already have terminal status (completed or failed)")
    parser.add_argument("--model", type=str, default="default", 
                        choices=["default", "deepseek_v3_0324"],
                        help="Model to use for DSPy default LM: 'default' uses get_default_lm(), 'deepseek_v3_0324' uses get_deepseek_v3_0324()")
    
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
    run_name = f"GAIA_EVAL{agent_suffix}_{timestamp}"

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f"/app/data/logs/gaia/evaluate/{run_name}.log"),
            logging.StreamHandler(sys.stdout)
        ]
    )

    logger = logging.getLogger(__name__)

    logger.info(f"Args: \n{json.dumps(vars(args), indent=2, default=str)}")
    
    # Load and filter data
    train, val = get_static_train_val_split()
    if args.splits == ["validation"]:
        df = val
    elif args.splits == ["train"]:
        df = train
    elif set(args.splits) == {"validation", "train"}:
        df = pd.concat([train, val])
    else:
        raise ValueError(f"Invalid splits: {args.splits}")

    df = filter_by_level(df, args.levels)
    
    # Apply tools filtering if provided
    if args.tools_whitelist:
        logger.info(f"Filtering by tools whitelist: {args.tools_whitelist}")
        df = filter_tasks_by_tool_combination(df, whitelist_tools=args.tools_whitelist)
    
    if args.include_tools:
        logger.info(f"Filtering by include_tools: {args.include_tools}")
        df = filter_tasks_by_tool_combination(df, include_tools=args.include_tools)
    
    # Apply sampling first for reproducibility
    if args.num_samples:
        df = df.sample(n=args.num_samples, random_state=args.random_state)
        logger.info(f"Sampled {len(df)} tasks with random_state={args.random_state}")
    
    # Select LM based on model argument (needed for resume filtering)
    if args.model == "default":
        lm = get_default_lm()
    elif args.model == "deepseek_v3_0324":
        lm = get_deepseek_v3_0324()
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    dspy.configure(lm=lm)
    lm_model = dspy.settings.lm.model
    
    # Apply resume filtering after sampling to skip already-completed tasks from the original sample
    if args.resume:
        logger.info(f"Resume mode enabled: fetching terminal task_ids for agent_type='{args.agent_type}', attempt={args.attempt}, lm_model='{lm_model}'")
        terminal_task_ids = list_terminal_task_ids_for_eval(
            experiment_name=EXPERIMENT_NAME,
            agent_type=args.agent_type,
            attempt=args.attempt,
            lm_model=lm_model,
        )
        
        if terminal_task_ids:
            initial_count = len(df)
            df = df[~df['task_id'].isin(list(terminal_task_ids))]
            df  = cast(pd.DataFrame, df)
            filtered_count = initial_count - len(df)
            logger.info(f"Filtered out {filtered_count} tasks with terminal status (completed or failed)")
            logger.info(f"Remaining tasks to evaluate: {len(df)}")
        else:
            logger.info("No terminal task_ids found, proceeding with all tasks")
    
    logger.info(f"Evaluating {len(df)} questions")
    level_dist = df['Level'].value_counts().sort_index()
    for level, count in level_dist.items():
        logger.info(f"  Level {level}: {count}")
    
    # Prepare examples and evaluate
    examples = prepare_examples(df)

    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.dspy.autolog(  # type: ignore - mlflow lazy loads dspy
        log_evals=True, 
        log_traces_from_eval=True,
        )

    with mlflow.start_run(
            run_name=run_name,
            tags={
                "attempt": str(args.attempt),
            },
        ):
        
        mlflow.log_params({
            "levels": args.levels,
            "num_samples": args.num_samples,
            "random_state": args.random_state,
            "num_threads": args.num_threads,
            "lm_model": lm_model,
            "multimodal_lm_model": MULTIMODAL_LM_MODEL,
            "splits": args.splits,
            "tools_whitelist": args.tools_whitelist,
            "include_tools": args.include_tools,
            "agent_type": args.agent_type,
            "resume": args.resume,
        })
        mlflow.set_tag("kind", "eval")
        mlflow.set_tag("agent_type", args.agent_type)
        mlflow.set_tag("model", lm_model)

    
        evaluator = Evaluate(
            devset=examples, 
            metric=gaia_metric, 
            num_threads=args.num_threads, 
            display_progress=True,
            provide_traceback=True,
            )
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
                
            results = evaluator(module)
                            
            logger.info(f"Score: {results}")
            
        except Exception as e:
            logger.exception(f"Evaluation failed: {e}")
            mlflow.set_tag("status", "failed")
            logger.info(f"In exception handler: stderr_closed={getattr(sys.stderr, 'closed', False)}, type={type(sys.stderr)}")
            raise  # Re-raise to ensure non-zero exit code


if __name__ == "__main__":
    main()