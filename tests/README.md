# Exo Testing

This directory contains the test suite for the Exo project.

## Running Tests

You can run the tests in two ways:

### Using Docker

```bash
docker-compose -f docker-compose.test.yml up -d 

# run starts new container
docker-compose -f docker-compose.test.yml run --rm exo-test pytest
# exec runs in existing container. use exec to share env between containers
docker-compose -f docker-compose.test.yml exec exo-test bash

# show logs
pytest -vs --log-cli-level=INFO tests/react_agent/test_integration.py 

# run single test
pytest -v --log-cli-level=INFO tests/react_agent/test_integration.py::test_full_flow_with_code_execution_and_review

# integration tests are excluded by default via pytest.ini addopts
# these live-fire external service tools (web search, web browse, wikipedia, etc)
pytest -m integration

pytest -m integration -vs --log-cli-level=INFO
```

### Running Specific Test Suites

```bash
# Run all tests (excludes integration and vanilla by default)
pytest

# Run react agent tests
pytest tests/react_agent/

# Run integration tests
pytest tests/integration/

# Run supervisor integration tests
pytest tests/integration/supervisor/

# Run vanilla ReAct module tests (unit tests)
pytest -m vanilla

# Run vanilla integration tests
pytest -m "integration and vanilla"

# Run regular agent tests (exclude vanilla)
pytest -m "not vanilla"

# Run with verbose output
pytest -v --log-cli-level=INFO
```

## Test Structure

### Core Files
- `conftest.py` - Contains pytest fixtures, mock helpers, and test configuration
- `vanilla/conftest.py` - Fixtures for VanillaReActModule tests (auto-inherits from tests/conftest.py)
- `test_*.py` - Individual test modules

### Test Directories
- `react_agent/` - Component tests for the React Agent functionality
- `integration/` - Integration tests for full system flows
  - `test_vanilla_describe_tools.py` - Integration tests for vanilla describe tools

### Test Markers
- `@pytest.mark.vanilla` - Tests for VanillaReActModule (can be run separately)
- `@pytest.mark.integration` - Integration tests that make real external calls

## Test Architecture

The test suite uses a two-tier approach:

1. **Component Tests** - Deep integration tests with real DSPy modules and mocked LLMs
2. **System Tests** - High-level integration tests with mocked components

## Adding New Tests

1. Create a new test file named `test_<module_name>.py`
2. Import the module you want to test
3. Write test functions that follow the naming convention `test_*`
4. Use proper mocking instead of environment variables
5. Use the helper functions in `conftest.py` for consistent mocking

## Best Practices

- Use fixtures in `conftest.py` for setup and teardown
- Mock external dependencies instead of using environment variables
- Ensure tests are isolated and don't depend on each other
- Use descriptive test names that explain what's being tested
- Use the provided mock factories for consistent testing patterns
- Separate component testing from system orchestration testing

## Vanilla ReAct Module Tests

Vanilla tests are organized in the `tests/vanilla/` directory, separate from main agent tests.

### Directory Structure

```
tests/
├── vanilla/                         # Vanilla ReAct module tests
│   ├── conftest.py                  # Vanilla unit test fixtures
│   ├── test_vanilla_react_module.py # Vanilla unit tests
│   └── integration/                 # Vanilla integration tests
│       ├── conftest.py              # Vanilla integration fixtures
│       └── test_vanilla_describe_tools.py
```


### Running Tests

```bash
# task agent unit tests
pytest

# task agent integration tests
pytest -m integration

# vanilla react agent unit tests
pytest tests/vanilla/

# vanilla react agent integration tests
pytest -m integration tests/vanilla 
```

### Available Fixtures

#### Unit Test Fixtures (`tests/vanilla/conftest.py`)

- `mock_vanilla_react_module` - Fully mocked VanillaReActModule for unit tests
- `mock_vanilla_describe_image_module` - Mocked vanilla describe image module
- `mock_vanilla_describe_audio_module` - Mocked vanilla describe audio module
- `mock_vanilla_describe_pdf_module` - Mocked vanilla describe PDF module

#### Integration Test Fixtures (`tests/vanilla/integration/conftest.py`)

- `mock_vanilla_agent` - VanillaReActModule with real describe modules for integration tests

### Example: Unit Test

```python
def test_tool_collection(mock_vanilla_react_module):
    """Test that tools are collected correctly."""
    module = mock_vanilla_react_module
    
    # Create mock adapters
    mock_browser = MagicMock()
    mock_code_interpreter = MagicMock()
    
    # Test tool collection
    tools = module._collect_all_tools(
        browser_use_adapter=mock_browser,
        code_interpreter_connection=mock_code_interpreter
    )
    
    assert isinstance(tools, dict)
    assert "describe_image" in tools
```

### Example: Integration Test

```python
@pytest.mark.integration
def test_describe_tool_integration(mock_vanilla_agent):
    """Test describe tools with real external calls."""
    module = mock_vanilla_agent
    
    # Create real resources
    browser_adapter = BrowserUseAdapter(...)
    code_interpreter = CodeInterpreterConnection(...)
    
    # Get describe tools
    tools = module._create_describe_tools_vanilla(
        browser_use_adapter=browser_adapter,
        code_interpreter_connection=code_interpreter
    )
    
    # Test real describe call
    result = tools["describe_image"]("https://example.com/image.jpg")
    assert result  # Got a description
```