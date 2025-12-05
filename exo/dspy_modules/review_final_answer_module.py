from exo.prompts.graph.react_agent.review_final_answer import REVIEW_FINAL_ANSWER_INSTRUCTIONS
from exo.models.signatures import FinalAnswerReviewStepSignature
from .base import BaseModule

class ReviewFinalAnswerModule(BaseModule):
    """Review final answer module."""
    
    def __init__(self):
        super().__init__(
            signature=FinalAnswerReviewStepSignature,
            instructions=REVIEW_FINAL_ANSWER_INSTRUCTIONS,
            module_type="review_final_answer"
        )