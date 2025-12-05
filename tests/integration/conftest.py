import pytest


@pytest.fixture
def mock_agent():
    """Create a ReActAgent with all DSPy modules mocked for integration testing.
    uses real route config with real tools for integration tests

    This fixture provides a ReActAgent with mocked DSPy modules so that integration
    tests can focus on testing real external API calls without making LLM calls.
    """
    from tests.conftest import MockDspyModule
    from exo.graphs.react_agent import ReActAgent
    from exo.route_config import create_default_route_config
    from exo.dspy_modules.describe import DescribeImageModule, DescribeAudioModule, DescribePDFModule
    from exo.model_utils import get_multimodal_lm
    from exo.tools.web.browser_use_adapter import BrowserUseAdapter

    cheap_multimodal_lm = get_multimodal_lm(model="gemini/gemini-2.5-flash-lite")

    describe_image_module = DescribeImageModule(lm=cheap_multimodal_lm)
    describe_audio_module = DescribeAudioModule(lm=cheap_multimodal_lm)
    describe_pdf_module = DescribePDFModule(lm=cheap_multimodal_lm)

    browser_use_adapter = BrowserUseAdapter(
            agent_id='integration_tests',
            cookie_file="/app/exo/tools/web/cookies.json",
            temp_dir="/app/data/.cache/browser_use_temp",
            headless=True,
        )

    agent = ReActAgent(
        query="Integration test query",
        context="Integration test context",
        reflection_module=MockDspyModule(),
        routes_config=create_default_route_config(),  # Use real route config for integration tests
        domain_router_module=MockDspyModule(),
        # DISABLED: review_final_answer_module=MockDspyModule(),
        browser_use_adapter=browser_use_adapter,
        describe_image_module=describe_image_module,
        describe_audio_module=describe_audio_module,
        describe_pdf_module=describe_pdf_module,
    )

    yield agent
    agent.close()
