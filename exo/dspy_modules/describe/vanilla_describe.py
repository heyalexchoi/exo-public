"""Vanilla describe modules - simple multimodal with just context, no agent state."""
import dspy

from exo.dspy_modules.describe.base import DescribeModule
from exo.prompts.graph.react_agent.shared_instructions import get_shared_vanilla_describe_instructions

class VanillaBaseDescribeSignature(dspy.Signature):
    """Base signature for vanilla describe modules - just context, no agent state."""
    
    context: str = dspy.InputField(desc="Agent's provided context")
    description: str = dspy.OutputField(desc="Description of the media")


class VanillaDescribeImageSignature(VanillaBaseDescribeSignature):
    """Signature for describing images with vanilla context only."""
    
    image: dspy.Image = dspy.InputField(desc="The image to describe")


class VanillaDescribeAudioSignature(VanillaBaseDescribeSignature):
    """Signature for describing audio with vanilla context only."""
    
    audio: dspy.Audio = dspy.InputField(desc="The audio to describe")


class VanillaDescribePDFSignature(VanillaBaseDescribeSignature):
    """Signature for describing PDFs with vanilla context only."""
    
    pdf: dspy.Image = dspy.InputField(desc="The PDF to describe")


class VanillaDescribeImageModule(DescribeModule):
    """Vanilla image description - just context, no agent state."""
    
    def __init__(self):
        instructions = get_shared_vanilla_describe_instructions("image")
        super().__init__(
            signature=VanillaDescribeImageSignature,
            instructions=instructions,
            module_type="vanilla_describe_image",
        )

class VanillaDescribeAudioModule(DescribeModule):
    """Vanilla audio description - just context, no agent state."""
    
    def __init__(self):
        instructions = get_shared_vanilla_describe_instructions("audio")
        super().__init__(
            signature=VanillaDescribeAudioSignature,
            instructions=instructions,
            module_type="vanilla_describe_audio",
        )


class VanillaDescribePDFModule(DescribeModule):
    """Vanilla PDF description - just context, no agent state."""
    
    def __init__(self):
        instructions = get_shared_vanilla_describe_instructions("pdf")
        super().__init__(
            signature=VanillaDescribePDFSignature,
            instructions=instructions,
            module_type="vanilla_describe_pdf",
        )

