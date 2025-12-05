"""
Simple GAIA optimization using DSPy GEPA.

# debug gepa
python -m gaia.optimize.optimize_program \
  --levels 1 \
  --num_val_samples 1 \
  --random_state 1 \
  --num_threads 1 \
  --max_full_evals 3 \
  --reflection_minibatch_size 1

# there's 5 train, 5 val lvl 1 tasks that use web browser / search engine only
python -m gaia.optimize.optimize_program \
  --levels 1 \
  --random_state 1 \
  --num_threads 5 \
  --max_full_evals 5 \
  --reflection_minibatch_size 3 \
  --tools_whitelist web_browser search_engine

# curriculum 2, wikipedia
  python -m gaia.optimize.optimize_program \
  --levels 1 \
  --random_state 1 \
  --num_threads 10 \
  --max_full_evals 3 \
  --reflection_minibatch_size 3 \
  --include_tools wikipedia

# level 1 general
python -m gaia.optimize.optimize_program \
  --levels 1 \
  --num_val_samples 10 \
  --max_full_evals 5 \
  --random_state 2 \
  --num_threads 10 \
  --reflection_minibatch_size 3 

# level 2 all tools, 8 iterations, 2 full evals
python -m gaia.optimize.optimize_program \
  --levels 2 \
  --num_val_samples 5 \
  --max_full_evals 2 \
  --random_state 10 \
  --num_threads 5 \
  --reflection_minibatch_size 3 \
  --num_iterations 8 \

# resume from previous run (GEPA will load checkpoint and continue)
# apparently gepa resume does NOT work UNLESS you add dir `prog_candidates` to the log dir (sibling to gepa_state.bin)
# you should also match the random state for the iteration that is being resumed
# if successful, gepa should log "Loading gepa state from run dir"

python -m gaia.optimize.optimize_program \
  --levels 2 \
  --num_val_samples 5 \
  --max_full_evals 2 \
  --random_state 8 \
  --num_threads 5 \
  --reflection_minibatch_size 3 \
  --num_iterations 8 \
  --resume_from /app/data/logs/gaia/optimize/GAIA_OPTIMIZE_2025-11-04_21-27-26

"""
# dspy gepa uses parallelizer which re-runs "stragglers", eg last remaining futures going over 120s timeout.
# my tasks go way over this timeout so need to get rid of this
from exo.utils.dspy_utils.parallelizer_patch import apply_parallel_executor_monkeypatch
apply_parallel_executor_monkeypatch(timeout=0, straggler_limit=0)

# Enable Python faulthandler early for native crash diagnostics
try:
    import faulthandler
    import pathlib
    _fh_dir = pathlib.Path("/app/data/logs/faulthandler")
    _fh_dir.mkdir(parents=True, exist_ok=True)
    _fh_file = open(_fh_dir / "dump.log", "w")
    faulthandler.enable(file=_fh_file, all_threads=True)
except Exception:
    pass

# TEMPORARY: Disable DSPy event logging to avoid stderr issues
import logging
logging.raiseExceptions = False  # Try to prevent dspy logging exception when stderr closed

import argparse
from datetime import datetime
import dspy
import os
import mlflow
import sys
import json
import pandas as pd
import gc
import tracemalloc
from exo.utils.dspy_utils.fs import COMPILED_MODULES_DIR
from exo.utils.monitoring_utils import MemoryMonitor
from exo.constants.mlflow import EXPERIMENT_NAME
from exo.utils.git_utils import get_git_info
from gaia.dataset.loader import get_static_train_val_split, filter_by_level, prepare_examples
from gaia.dataset.tools import filter_tasks_by_tool_combination, TOOL_CATEGORIES
from exo.dspy_modules.task_agent_module import TaskAgentModule
from gaia.metrics.program_metric import gaia_metric_with_feedback
from exo.model_utils import get_default_lm, MULTIMODAL_LM_MODEL, get_gepa_reflection_lm
from exo.gepa.teleprompt import FullTraceGEPA

def main():
    parser = argparse.ArgumentParser(description="Optimize GAIA performance using GEPA")
    parser.add_argument("--levels", type=int, nargs="+", default=[1,2,3], help="Difficulty levels to include")
    parser.add_argument("--num_train_samples", type=int, help="Number of train samples to use")
    parser.add_argument("--num_val_samples", type=int, help="Number of val samples to use")
    parser.add_argument("--random_state", type=int, default=42, help="Random state")
    parser.add_argument("--num_threads", type=int, default=10, help="Number of threads to use")
    parser.add_argument("--auto", type=str, choices=['light', 'medium', 'heavy'], help="Auto mode to use")
    parser.add_argument("--max_metric_calls", type=int, help="Maximum number of metric calls to use")
    parser.add_argument("--max_full_evals", type=int, help="Maximum number of full evals to use")
    parser.add_argument("--reflection_minibatch_size", type=int, default=3, help="Reflection minibatch size")
    parser.add_argument("--num_iterations", type=int, default=1, help="Number of optimization iterations to run")
    parser.add_argument("--tools_whitelist", type=str, nargs="+", 
                        choices=list(TOOL_CATEGORIES.keys()),
                        help="Whitelist of allowed tools (e.g., web_browser search_engine calculator)")
    parser.add_argument("--include_tools", type=str, nargs="+", 
                        choices=list(TOOL_CATEGORIES.keys()),
                        help="Tools that must be present for tasks to be included")
    parser.add_argument("--resume_from", type=str, help="Path to log_dir to resume optimization from (e.g., /app/data/logs/gaia/optimize/GAIA_OPTIMIZE_2025-11-03_10-30-45)")
    
    args = parser.parse_args()

    # Start memory tracking (required for memory snapshots)
    # If this fails, memory monitor will still work but snapshots will be unavailable
    try:
        tracemalloc.start()
    except Exception as e:
        print(f"Warning: Failed to start tracemalloc: {e}", file=sys.stderr)

    # Get git info early for logging and tracking
    git_info = get_git_info()

    # Set up basic logging to stream before iteration loop
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - [%(threadName)s] %(name)s: %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True
    )
    logger = logging.getLogger(__name__)
    
    # Log git info at the start
    logger.info("Optimize Program Start...")
    logger.info(f"Git commit: {git_info['commit']}")
    logger.info(f"Git branch: {git_info['branch']}")
    logger.info(f"Git dirty: {git_info['dirty']}")
    logger.info(f"Args: \n{json.dumps(vars(args), indent=2, default=str)}")

    # Load full dataset once before iterations
    train, val = get_static_train_val_split()
    train_filtered_by_level = filter_by_level(train, args.levels)
    val_filtered_by_level = filter_by_level(val, args.levels)

    # Apply tools whitelist filter if provided
    if args.tools_whitelist:
        train_filtered_by_level = filter_tasks_by_tool_combination(train_filtered_by_level, whitelist_tools=args.tools_whitelist)
        val_filtered_by_level = filter_tasks_by_tool_combination(val_filtered_by_level, whitelist_tools=args.tools_whitelist)
    
    # Apply include_tools filter if provided
    if args.include_tools:
        train_filtered_by_level = filter_tasks_by_tool_combination(train_filtered_by_level, include_tools=args.include_tools)
        val_filtered_by_level = filter_tasks_by_tool_combination(val_filtered_by_level, include_tools=args.include_tools)

    # Configure DSPy and MLflow once
    dspy.configure(lm=get_default_lm())
    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.dspy.autolog(  # type: ignore - mlflow lazy loads dspy
        log_compiles=True, 
        log_traces_from_compile=True,
    )

    reflection_lm = get_gepa_reflection_lm()
    
    # Module will be updated in each iteration
    module = TaskAgentModule.load_default()
    
    # Create memory monitor (will be started/stopped per iteration)
    # If creation fails, monitor will be None and checks will be skipped
    try:
        memory_monitor = MemoryMonitor(
            logger=logger,
            initial_threshold_gb=10.0,
            check_interval_seconds=60.0,
            top_n=20
        )
    except Exception as e:
        logger.warning(f"Failed to create memory monitor: {e}. Memory monitoring will be disabled.")
        memory_monitor = None
    
    # Run optimization loop
    for iteration in range(args.num_iterations):
        # Increment random_state for each iteration to get different samples
        current_random_state = args.random_state + iteration
        
        # Create iteration-specific identifiers
        # Use existing log_dir if resuming, otherwise create new one
        if args.resume_from and iteration == 0:
            log_dir = args.resume_from
            if not os.path.exists(log_dir):
                raise ValueError(f"Resume directory does not exist: {log_dir}")
            run_name = os.path.basename(log_dir)
            timestamp = run_name.replace("GAIA_OPTIMIZE_", "")
            logger.info(f"Resuming from existing log directory: {log_dir}")
        else:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            run_name = f"GAIA_OPTIMIZE_{timestamp}"
            log_dir = f"/app/data/logs/gaia/optimize/{run_name}"
            os.makedirs(log_dir, exist_ok=True)

        # Add file handler to root logger for this iteration (stream handler already configured)
        file_handler = logging.FileHandler(f"{log_dir}/logs.log")
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(levelname)s - [%(threadName)s] %(name)s: %(message)s'
        ))
        root_logger = logging.getLogger()  # Get root logger
        root_logger.addHandler(file_handler)

        # Attach file handler to DSPy's logger if not already present
        dspy_logger = logging.getLogger("dspy")
        if file_handler not in dspy_logger.handlers:
            dspy_logger.addHandler(file_handler)
        gepa_logger = logging.getLogger("gepa")
        if file_handler not in gepa_logger.handlers:
            gepa_logger.addHandler(file_handler)
        
        logger.info(f"Starting iteration {iteration + 1}/{args.num_iterations}")
        logger.info(f"Random state for this iteration: {current_random_state}")
        
        # Check memory at start of iteration
        if memory_monitor:
            memory_monitor.check_now()
        
        # Sample train and val with current random state
        if args.num_train_samples:
            train_sampled = train_filtered_by_level.sample(n=args.num_train_samples, random_state=current_random_state)
        else:
            train_sampled = train_filtered_by_level
        
        if args.num_val_samples:
            val_sampled = val_filtered_by_level.sample(n=args.num_val_samples, random_state=current_random_state)
        else:
            val_sampled = val_filtered_by_level
        
        # Prepare examples
        train_examples = prepare_examples(train_sampled)
        val_examples = prepare_examples(val_sampled)

        logger.info(f"Training: {len(train_examples)} examples")
        train_level_dist = train_sampled['Level'].value_counts().sort_index()
        for level, count in train_level_dist.items():
            logger.info(f"  Train Level {level}: {count}")
        
        logger.info(f"Validation: {len(val_examples)} examples")
        val_level_dist = val_sampled['Level'].value_counts().sort_index()
        for level, count in val_level_dist.items():
            logger.info(f"  Val Level {level}: {count}")

        auto = args.auto
        max_metric_calls = args.max_metric_calls
        max_full_evals = args.max_full_evals
        reflection_minibatch_size = args.reflection_minibatch_size
        
        # Use our full-trace GEPA wrapper
        gepa = FullTraceGEPA(
            metric=gaia_metric_with_feedback, 
            auto=auto,
            max_metric_calls=max_metric_calls,
            max_full_evals=max_full_evals,
            reflection_lm=reflection_lm,
            log_dir=log_dir,
            track_stats=True,
            track_best_outputs=True,
            num_threads=args.num_threads,
            reflection_minibatch_size=reflection_minibatch_size,
        )
        
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({
                "optimizer": "GEPA",
                "lm_model": dspy.settings.lm.model,
                "multimodal_lm_model": MULTIMODAL_LM_MODEL,
                "reflection_lm_model": reflection_lm.model,
                "iteration": iteration,
                "random_state": current_random_state,
                "git_commit": git_info["commit"],
                "git_branch": git_info["branch"],
                "git_dirty": git_info["dirty"],
                **{f"args_{k}": str(v) for k, v in vars(args).items()},
            })
            mlflow.set_tag("kind", "optimize")
            
            try:
                
                logger.info("Running GEPA optimization...")
                
                # Start background memory monitoring during compile
                if memory_monitor:
                    memory_monitor.start()
                
                try:
                    module = gepa.compile(
                        student=module,
                        trainset=train_examples,
                        valset=val_examples,
                    )
                finally:
                    # Stop background monitoring after compile
                    if memory_monitor:
                        memory_monitor.stop()
                
                save_path = os.path.join(COMPILED_MODULES_DIR, f"{timestamp}.json")
                module.save(save_path)
                
                logger.info(f"Optimized module saved to {save_path}")
                
                # Check memory after GEPA compile
                if memory_monitor:
                    memory_monitor.check_now()
                
                # Explicit cleanup to release memory before next iteration
                logger.info("Cleaning up iteration resources...")
                del train_examples, val_examples, train_sampled, val_sampled, gepa
                gc.collect()
                
                # Check memory after cleanup
                logger.info("Memory after cleanup:")
                if memory_monitor:
                    memory_monitor.check_now()
                
            except Exception as e:
                logger.exception(f"Optimization failed: {e}")
                mlflow.set_tag("status", "failed")
                logger.info(f"In exception handler: stderr_closed={getattr(sys.stderr, 'closed', False)}, type={type(sys.stderr)}")
                raise  # Re-raise to ensure non-zero exit code
            finally:
                # Clean up file handler for this iteration
                root_logger.removeHandler(file_handler)
                if file_handler in dspy_logger.handlers:
                    dspy_logger.removeHandler(file_handler)
                if file_handler in gepa_logger.handlers:
                    gepa_logger.removeHandler(file_handler)
                file_handler.close()


if __name__ == "__main__":
    main()