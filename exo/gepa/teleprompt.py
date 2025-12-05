from typing import Any, Callable, Optional, Union, cast

import dspy
from dspy import GEPA
from dspy.teleprompt.gepa.gepa import GEPAFeedbackMetric

from exo.gepa.adapters.dspy_fulltrace_instruction_adapter.dspy_fulltrace_instruction_adapter import (
    DspyFullTraceInstructionAdapter,
)
from exo.gepa.strategies.component_selector import FullTraceComponentSelector
import logging

logger = logging.getLogger(__name__)

# Create a proper logger adapter that matches GEPa's LoggerProtocol
class GEPALoggerAdapter:
    """Logger adapter that matches GEPa's LoggerProtocol interface."""

    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def log(self, message: str):
        """Log a message using the standard Python logger."""
        self.logger.info(message)

BaseGEPA = cast(type, GEPA)
class FullTraceGEPA(BaseGEPA):
    """GEPA wrapper that uses our full-trace adapter and LLM-driven component selector.

    Mirrors the key constructor args used in gaia/optimize.py for drop-in replacement.
    """

    def __init__(
        self,
        metric: GEPAFeedbackMetric,  # type: ignore[valid-type]
        *,
        # Budget config
        auto: Optional[str] = None,
        max_full_evals: Optional[int] = None,
        max_metric_calls: Optional[int] = None,
        # Reflection config
        reflection_minibatch_size: int = 3,
        candidate_selection_strategy: str = "pareto",
        reflection_lm: dspy.LM,
        skip_perfect_score: bool = True,
        add_format_failure_as_feedback: bool = False,
        
        # Merge
        use_merge: bool = True,
        max_merge_invocations: Optional[int] = 5,
        # Evaluation
        num_threads: Optional[int] = None,
        failure_score: float = 0.0,
        perfect_score: float = 1.0,
        # Logging
        log_dir: Optional[str] = None,
        track_stats: bool = False,
        use_wandb: bool = False,
        wandb_api_key: Optional[str] = None,
        wandb_init_kwargs: Optional[dict[str, Any]] = None,
        track_best_outputs: bool = False,
        use_mlflow: bool = False,
        # Reproducibility
        seed: Optional[int] = 0,
    ) -> None:
        super().__init__(
            metric=metric, 
            auto=auto, 
            max_full_evals=max_full_evals, 
            max_metric_calls=max_metric_calls, 
            reflection_minibatch_size=reflection_minibatch_size, 
            candidate_selection_strategy=candidate_selection_strategy, 
            reflection_lm=reflection_lm, 
            skip_perfect_score=skip_perfect_score, 
            add_format_failure_as_feedback=add_format_failure_as_feedback, 
            use_merge=use_merge, 
            max_merge_invocations=max_merge_invocations, 
            num_threads=num_threads, 
            failure_score=failure_score, 
            perfect_score=perfect_score, 
            log_dir=log_dir, 
            track_stats=track_stats, 
            use_wandb=use_wandb,
            wandb_api_key=wandb_api_key,
            wandb_init_kwargs=wandb_init_kwargs,
            track_best_outputs=track_best_outputs,
            use_mlflow=use_mlflow,
            seed=seed,
        )

    def compile(
        self,
        student: dspy.Module,
        *,
        trainset: list[dspy.Example],
        teacher: Optional[dspy.Module] = None,
        valset: Optional[list[dspy.Example]] = None,
    ) -> dspy.Module:
        assert trainset and len(trainset) > 0
        assert teacher is None, "Teacher is not supported in this wrapper."

        # Feedback map for predictors
        from typing import Callable, Any as _Any
        def feedback_fn_creator(pred_name: str, predictor):
            def feedback_fn(predictor_output: dict[str, Any], predictor_inputs: dict[str, Any], module_inputs: dspy.Example, module_outputs: dspy.Prediction, captured_trace: list[tuple[Any, dict[str, Any], dspy.Prediction]]):
                trace_for_pred = [(predictor, predictor_inputs, predictor_output)]
                metric_callable = cast(Callable[[dspy.Example, dspy.Prediction, _Any, str | None, _Any], _Any], self.metric_fn)
                metric_out = metric_callable(module_inputs, module_outputs, captured_trace, pred_name, trace_for_pred)
                if hasattr(metric_out, "feedback"):
                    if metric_out["feedback"] is None:
                        metric_out["feedback"] = f"This trajectory got a score of {metric_out['score']}."
                    return metric_out
                else:
                    return dict(score=metric_out, feedback=f"This trajectory got a score of {metric_out}.")
            return feedback_fn

        feedback_map = {k: feedback_fn_creator(k, v) for k, v in student.named_predictors()}

        adapter = DspyFullTraceInstructionAdapter(
            student_module=student,
            metric_fn=cast(Callable[..., Any], self.metric_fn),
            feedback_map=feedback_map,
            failure_score=self.failure_score,
            num_threads=self.num_threads,
            add_format_failure_as_feedback=self.add_format_failure_as_feedback,
            rng=None if self.seed is None else __import__("random").Random(self.seed),
            reflection_lm=self.reflection_lm or dspy.settings.lm,
        )

        self.component_selector = FullTraceComponentSelector(lm=self.reflection_lm, adapter=adapter)
        component_selector = self.component_selector
        
        

        # Seed program
        base_program = {name: str(getattr(pred.signature, "instructions", "")) for name, pred in student.named_predictors()}

        # Budget
        if self.auto is not None:
            self.max_metric_calls = self.auto_budget(
                num_preds=len(student.predictors()),
                num_candidates={"light": 6, "medium": 12, "heavy": 18}[self.auto],
                valset_size=len(valset) if valset is not None else len(trainset),
            )
        elif self.max_full_evals is not None:
            self.max_metric_calls = self.max_full_evals * (len(trainset) + (len(valset) if valset is not None else 0))
        assert self.max_metric_calls is not None, "Either auto, max_full_evals, or max_metric_calls must be set."

        from gepa import GEPAResult, optimize

        valset = valset or trainset
        rl = self.reflection_lm
        gepa_result: GEPAResult = optimize(
            seed_candidate=base_program,
            trainset=trainset,
            valset=valset,
            adapter=adapter,
            reflection_lm=(lambda prompt: rl(prompt)[0]) if rl is not None else None,
            candidate_selection_strategy=self.candidate_selection_strategy,
            skip_perfect_score=self.skip_perfect_score,
            reflection_minibatch_size=self.reflection_minibatch_size,
            module_selector=component_selector,
            perfect_score=int(self.perfect_score),
            use_merge=self.use_merge,
            max_merge_invocations=self.max_merge_invocations or 5,
            max_metric_calls=self.max_metric_calls,
            logger=GEPALoggerAdapter(logger),
            run_dir=self.log_dir,
            use_wandb=self.use_wandb,
            wandb_api_key=self.wandb_api_key,
            wandb_init_kwargs=self.wandb_init_kwargs,
            use_mlflow=self.use_mlflow,
            track_best_outputs=self.track_best_outputs,
            display_progress_bar=True,
            raise_on_exception=True,
            seed=self.seed if self.seed is not None else 0,
        )

        new_prog = adapter.build_program(gepa_result.best_candidate)
        if self.track_stats:
            from dspy.teleprompt.gepa.gepa import DspyGEPAResult
            new_prog.detailed_results = DspyGEPAResult.from_gepa_result(gepa_result, adapter)
        return new_prog


