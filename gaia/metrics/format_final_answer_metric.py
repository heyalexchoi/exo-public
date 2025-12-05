import dspy
from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback
from typing import Optional, cast
from dspy.teleprompt.gepa.gepa_utils import DSPyTrace
from gaia.scorer import question_scorer


def format_final_answer_metric(example: dspy.Example, pred: dspy.Prediction, trace=None) -> float:
    """GAIA metric using question_scorer."""
    predicted_answer= cast(Optional[str], pred.formatted_answer)
    if predicted_answer is None:
        return 0.0
    return 1.0 if question_scorer(model_answer=predicted_answer, ground_truth=example.answer) else 0.0

class FormatFinalAnswerFeedbackMetric:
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
        raw_score = format_final_answer_metric(example=example, pred=pred, trace=trace)

        predicted_answer = cast(Optional[str], pred.formatted_answer)
        
        if raw_score == 1.0:
            adjusted_score = raw_score
            feedback = f"The predicted answer \"{predicted_answer}\" is correct. Score: {adjusted_score}"
        else:
            adjusted_score = raw_score
            feedback = f"The predicted answer \"{predicted_answer}\" is incorrect. The correct answer is \"{example.answer}\". Make sure the instructions provide clear and generalizable guidance for formatting the answer as needed."

        return ScoreWithFeedback(score=adjusted_score, feedback=feedback)

gaia_metric_with_feedback = FormatFinalAnswerFeedbackMetric()