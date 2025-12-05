import dspy
from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback
from typing import Optional, cast
from dspy.teleprompt.gepa.gepa_utils import DSPyTrace
from gaia.scorer import question_scorer


def gaia_metric(example: dspy.Example, pred: dspy.Prediction, trace=None) -> float:
    """GAIA metric using question_scorer."""
    predicted_answer= cast(Optional[str], pred.answer)
    if predicted_answer is None:
        return 0.0
    return 1.0 if question_scorer(model_answer=predicted_answer, ground_truth=example.answer) else 0.0

class GAIAFeedbackMetric:
    def __call__(
        self, 
        gold: dspy.Example, 
        pred: dspy.Prediction,
        trace: Optional["DSPyTrace"]=None, 
        pred_name: str | None = None,
        pred_trace: Optional["DSPyTrace"] = None,
    ) -> ScoreWithFeedback:
        """
        GAIA metric using question_scorer. NOTE THAT FULL TRACE REFLECTOR / COMPONENT SELECTOR RELIES ON FEEDBACK CONTAINING SCORE AND CORRECT ANSWER.
        """
        example = gold
        raw_score = gaia_metric(example=example, pred=pred, trace=trace)

        predicted_answer = cast(Optional[str], pred.answer)
        error = cast(Optional[str], pred.error)

        # NOTE THAT FULL TRACE REFLECTOR / COMPONENT SELECTOR RELIES ON FEEDBACK CONTAINING SCORE AND CORRECT ANSWER.
        # adjust score so that
        # if no errors, but answer is not correct, score is 0.1 instead of 0
        # if error, then multiply len of trace by 0.001
        # this is rough proxy for progress on fixing errors. presumably if one error is fixed, then the trace will proceed farther
        # CORRECT ANSWER
        if raw_score == 1.0:
            adjusted_score = raw_score
            feedback = f"The predicted answer \"{predicted_answer}\" is correct. Score: {adjusted_score}"
        # WRONG ANSWER BUT NO ERROR
        elif error is None:
            adjusted_score = 0.1
            feedback = f"The predicted answer \"{predicted_answer}\" is incorrect. The correct answer is \"{example.answer}\". This trace is awarded {adjusted_score} score for completing without an error. Score: {adjusted_score}"
        # ERROR AND HAVE TRACE
        elif trace is not None:
            trace_len = len(trace)
            adjusted_score =  trace_len * 0.001
            feedback = f"No answer provided. The correct answer is \"{example.answer}\". The task completed with an error: \"{error}\". This trace is awarded {adjusted_score} score for completing {trace_len} steps before erroring. Score: {adjusted_score}."
        # ERROR AND NO TRACE
        else:
            adjusted_score = raw_score
            feedback = f"No answer provided. The correct answer is \"{example.answer}\". The task completed with an error: \"{error}\". Score: {adjusted_score}."

        return ScoreWithFeedback(score=adjusted_score, feedback=feedback)

gaia_metric_with_feedback = GAIAFeedbackMetric()