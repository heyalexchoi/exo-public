from exo.dspy_modules.base import BaseModule
import dspy
from exo.model_utils import get_multimodal_lm
from typing import Optional

class DescribeModule(BaseModule):
    """Describe module."""
    
    def __init__(self, signature: type[dspy.Signature], instructions: str, module_type: str, lm: Optional[dspy.LM] = None):
        super().__init__(signature=signature, instructions=instructions, module_type=module_type)
        lm = lm or get_multimodal_lm()
        self.predict.set_lm(lm=lm)