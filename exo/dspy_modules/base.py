import dspy


class BaseModule(dspy.Module):
    """Base module.
    
    This module supports pickling by storing the original signature class and instructions,
    then reconstructing the predict object during unpickling. This is necessary because
    dynamically created signatures (via with_instructions) cannot be pickled.
    """

    predict: dspy.ChainOfThought
    
    def __init__(self, signature: type[dspy.Signature], instructions: str, module_type: str):
        super().__init__()
        # Store original components for pickling/unpickling
        self._signature_class = signature
        self._instructions = instructions
        self._module_type = module_type
        
        self.predict = dspy.ChainOfThought(signature=signature.with_instructions(instructions))

    def forward(self, **kwargs):
        return self.predict(**kwargs)

    async def aforward(self, **kwargs):
        return self.predict(**kwargs)
    