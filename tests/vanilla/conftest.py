"""
Fixtures for VanillaReActModule tests.

Note: This conftest.py automatically inherits fixtures from tests/conftest.py,
but we need to explicitly import classes/functions we use to create our fixtures.
"""
import pytest
from unittest.mock import MagicMock
import dspy
from tests.conftest import MockDspyModule


@pytest.fixture
def mock_vanilla_describe_image_module():
    """Mock vanilla describe image module for unit tests."""
    mock_module = MockDspyModule()
    mock_module._mock.return_value = dspy.Prediction(description="Mock image description")
    return mock_module


@pytest.fixture
def mock_vanilla_describe_audio_module():
    """Mock vanilla describe audio module for unit tests."""
    mock_module = MockDspyModule()
    mock_module._mock.return_value = dspy.Prediction(description="Mock audio description")
    return mock_module


@pytest.fixture
def mock_vanilla_describe_pdf_module():
    """Mock vanilla describe PDF module for unit tests."""
    mock_module = MockDspyModule()
    mock_module._mock.return_value = dspy.Prediction(description="Mock PDF description")
    return mock_module


@pytest.fixture
def mock_vanilla_react_module(
    mock_vanilla_describe_image_module,
    mock_vanilla_describe_audio_module,
    mock_vanilla_describe_pdf_module,
):
    """Create VanillaReActModule with mocked vanilla describe modules for unit tests."""
    from exo.dspy_modules.vanilla_react_module import VanillaReActModule
    from unittest.mock import patch
    
    # Patch get_multimodal_lm at the import location to return a mock LM
    # This allows __init__ to complete without creating real LMs
    mock_lm = MagicMock()
    mock_lm.model = "mock/model"
    
    # Patch at the module where it's imported and used
    with patch('exo.dspy_modules.describe.base.get_multimodal_lm', return_value=mock_lm):
        module = VanillaReActModule()
    
    # Replace the real modules with mocks
    module.describe_image_module = mock_vanilla_describe_image_module
    module.describe_audio_module = mock_vanilla_describe_audio_module
    module.describe_pdf_module = mock_vanilla_describe_pdf_module
    
    return module

