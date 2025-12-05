import dspy
from exo.models.signatures import ReflectionStepSignature
from .base import BaseModule

REFLECTION_INSTRUCTIONS = (f"""
You are the Reflection Module of an AI Agent performing a task.

You are responsible for reflecting on the latest observation, summarizing it, and incorporating it into the agent's understanding of the task.

Carefully examine the latest observation, the action that produced it, your previous reflection, and history, and output a reflection that represents your current understanding of the task. Is information needed to complete or advance the task present in the observation? If so, be sure to reflect and document it appropriately.

Your reflection includes separate fields for facts and assumptions. It is important to distinguish between the two:
Facts = information from (1) previous reflection's facts, or (2) latest observation from tools
Assumptions = everything else, including your training knowledge
Only carry forward or add facts that came from tool observations. Your training data is not a valid source.

The reflection you output will become the agent's understanding of the task and will be used to guide the next action. Your observation summary will become the only record for the observation.
""")

class ReflectionModule(dspy.Module):
    """Reflection module with built-in retry logic.
    
    Automatically wraps the base predictor with dspy.Refine to retry on invalid outputs,
    specifically checking that required fields are not None (which can happen when the LM
    returns an empty response).
    """
    
    def __init__(self):
        super().__init__()
        
        # Create base predictor
        base_predictor = BaseModule(
            signature=ReflectionStepSignature,
            instructions=REFLECTION_INSTRUCTIONS,
            module_type="reflection"
        )
        
        # Wrap with Refine for automatic retries on invalid outputs
        from exo.metrics.react import reflection_metric
        
        self.predict = dspy.Refine(
            module=base_predictor,
            N=3,
            reward_fn=reflection_metric,
            threshold=1.0
        )
    
    def forward(self, **kwargs):
        return self.predict(**kwargs)