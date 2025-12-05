import pytest


@pytest.fixture
def mock_vanilla_agent():
    """Create VanillaReActModule with real vanilla describe modules for integration tests."""
    from exo.dspy_modules.vanilla_react_module import VanillaReActModule
    from exo.model_utils import get_multimodal_lm
    from exo.dspy_modules.describe.vanilla_describe import (
        VanillaDescribeImageModule,
        VanillaDescribeAudioModule,
        VanillaDescribePDFModule,
    )
    
    cheap_multimodal_lm = get_multimodal_lm(model="gemini/gemini-2.5-flash-lite")
    
    # Create vanilla describe modules (they don't accept lm in __init__)
    describe_image_module = VanillaDescribeImageModule()
    describe_audio_module = VanillaDescribeAudioModule()
    describe_pdf_module = VanillaDescribePDFModule()
    
    # Set the LM after instantiation
    describe_image_module.predict.set_lm(lm=cheap_multimodal_lm)
    describe_audio_module.predict.set_lm(lm=cheap_multimodal_lm)
    describe_pdf_module.predict.set_lm(lm=cheap_multimodal_lm)
    
    module = VanillaReActModule()
    # Replace with real modules
    module.describe_image_module = describe_image_module
    module.describe_audio_module = describe_audio_module
    module.describe_pdf_module = describe_pdf_module
    
    return module

