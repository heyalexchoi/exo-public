"""
Tests for GAIA dataset loader.

Run with: pytest tests/test_gaia_loader.py -v
"""
import pandas as pd
import pytest
import dspy
from typing import TYPE_CHECKING, cast

from gaia.dataset.loader import prepare_examples, remove_blacklisted_tasks, BLACKLIST_TASK_IDS

if TYPE_CHECKING:
    from gaia.dataset.loader import GAIAExample


@pytest.fixture
def mock_gaia_repo(tmp_path, monkeypatch):
    """
    Mock the GAIA dataset repository structure for testing.
    
    Creates a test directory that mimics the real GAIA repository structure
    and mocks snapshot_download to return this directory.
    """
    # Create mock repo structure matching real GAIA dataset
    repo_dir = tmp_path / "gaia_repo"
    files_dir = repo_dir / "2023" / "validation"
    files_dir.mkdir(parents=True)
    
    # Create test file in the proper location
    test_file = files_dir / "abcde-test-file.txt"
    test_file.write_text("Sample test data")
    
    # Mock snapshot_download to return our test repo directory
    def mock_snapshot_download(*args, **kwargs):
        return str(repo_dir)
    
    monkeypatch.setattr("gaia.dataset.loader.snapshot_download", mock_snapshot_download)
    
    return repo_dir


@pytest.fixture
def sample_gaia_dataframe() -> pd.DataFrame:
    """
    Create a sample GAIA dataset dataframe for testing.
    
    Mimics the structure of the actual GAIA dataset with all required columns.
    Uses relative file paths like the real GAIA dataset.
    """
    data = {
        "task_id": [
            "test-task-001",
            "test-task-002", 
            "test-task-003",
        ],
        "Question": [
            "What is the capital of France?",
            "What is 2 + 2?",
            "What data is in the file?",
        ],
        "Level": ["1", "1", "2"],  # Stored as strings in the dataset
        "Final answer": [
            "Paris",
            "4",
            "Sample test data",
        ],
        "file_name": ["", "", "abcde-test-file.txt"],  # Third example has a file
        # Use relative paths like the real GAIA dataset
        "file_path": ["", "", "2023/validation/abcde-test-file.txt"],
        "Annotator Metadata": [
            {
                "Steps": "1. Search for France capital\n2. Confirm it's Paris",
                "Number of steps": "2",
                "How long did this take?": "1 minute",
                "Tools": "Web browser",
                "Number of tools": "1",
            },
            {
                "Steps": "1. Add 2 and 2",
                "Number of steps": "1",
                "How long did this take?": "30 seconds",
                "Tools": "None",
                "Number of tools": "0",
            },
            {
                "Steps": "1. Read the file",
                "Number of steps": "1",
                "How long did this take?": "30 seconds",
                "Tools": "File reader",
                "Number of tools": "1",
            },
        ],
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_gaia_dataframe_with_blacklisted() -> pd.DataFrame:
    """Create a dataframe that includes a blacklisted task."""
    data = {
        "task_id": [
            "test-task-001",
            BLACKLIST_TASK_IDS[0],  # Include a blacklisted task
        ],
        "Question": [
            "What is the capital of France?",
            "This task is blacklisted",
        ],
        "Level": ["1", "2"],
        "Final answer": ["Paris", "N/A"],
        "file_name": ["", ""],
        "file_path": ["", ""],
        "Annotator Metadata": [
            {
                "Steps": "Some steps",
                "Number of steps": "1",
            },
            {
                "Steps": "Some steps",
                "Number of steps": "1",
            },
        ],
    }
    return pd.DataFrame(data)


class TestPrepareExamples:
    """Tests for prepare_examples function."""
    
    def test_prepare_examples_basic(self, sample_gaia_dataframe: pd.DataFrame, mock_gaia_repo) -> None:
        """Test that prepare_examples creates examples with correct attributes."""
        examples = prepare_examples(sample_gaia_dataframe)
        
        # Should return a list of dspy.Example
        assert isinstance(examples, list)
        assert len(examples) == 3
        assert all(isinstance(ex, dspy.Example) for ex in examples)
        
        # Cast for type checking
        if TYPE_CHECKING:
            examples = cast(list["GAIAExample"], examples)
        
        # Check first example (no file)
        ex = examples[0]
        assert ex.question == "What is the capital of France?"
        assert ex.answer == "Paris"
        assert ex.task_id == "test-task-001"
        assert ex.level == 1
        assert ex.number_of_steps == 2
        assert ex.context == ""  # No file
        assert "Search for France capital" in ex.human_steps
        
    def test_prepare_examples_with_file(self, sample_gaia_dataframe: pd.DataFrame, mock_gaia_repo) -> None:
        """Test that examples with files have context populated correctly."""
        examples = prepare_examples(sample_gaia_dataframe)
        
        # Cast for type checking
        if TYPE_CHECKING:
            examples = cast(list["GAIAExample"], examples)
        
        # Third example has a file
        ex_with_file = examples[2]
        assert ex_with_file.question == "What data is in the file?"
        assert ex_with_file.answer == "Sample test data"
        
        # Context should be populated with the copied file path
        assert ex_with_file.context != ""
        assert ex_with_file.context.startswith("File: /app/data/gaia/files/")
        assert ex_with_file.context.endswith("abcde.txt.")
        
        # Verify the file was actually copied
        import os
        # Extract the file path from context (format: "File: /path/to/file.")
        file_path = ex_with_file.context.replace("File: ", "").rstrip(".")
        assert os.path.exists(file_path), f"File should exist at {file_path}"
        
        # Verify file content
        with open(file_path, 'r') as f:
            content = f.read()
        assert content == "Sample test data"
        
    def test_prepare_examples_input_keys(self, sample_gaia_dataframe: pd.DataFrame, mock_gaia_repo) -> None:
        """Test that examples have correct input keys marked."""
        examples = prepare_examples(sample_gaia_dataframe)
        
        ex = examples[0]
        
        # Get input keys
        inputs = ex.inputs()
        assert "question" in inputs
        assert "context" in inputs
        assert "task_id" in inputs
        assert "level" in inputs
        assert "number_of_steps" in inputs
        
        # Verify that answer is NOT in inputs (it's an output)
        input_keys = inputs.keys()
        assert "answer" not in input_keys
        assert "human_steps" not in input_keys
        
    def test_prepare_examples_level_conversion(self, sample_gaia_dataframe: pd.DataFrame, mock_gaia_repo) -> None:
        """Test that Level is properly converted from string to int."""
        examples = prepare_examples(sample_gaia_dataframe)
        
        assert examples[0].level == 1
        assert examples[1].level == 1
        assert examples[2].level == 2
        assert all(isinstance(ex.level, int) for ex in examples)
        
    def test_prepare_examples_number_of_steps_handling(self, mock_gaia_repo) -> None:
        """Test handling of invalid number_of_steps values."""
        df = pd.DataFrame({
            "task_id": ["test-001", "test-002"],
            "Question": ["Q1", "Q2"],
            "Level": ["1", "1"],
            "Final answer": ["A1", "A2"],
            "file_name": ["", ""],
            "file_path": ["", ""],
            "Annotator Metadata": [
                {"Steps": "S1", "Number of steps": "invalid"},  # Invalid number
                {"Steps": "S2", "Number of steps": "3"},
            ],
        })
        
        examples = prepare_examples(df)
        
        # Invalid number should default to 20
        assert examples[0].number_of_steps == 20
        # Valid number should be parsed
        assert examples[1].number_of_steps == 3
        
    def test_prepare_examples_removes_blacklisted(
        self, sample_gaia_dataframe_with_blacklisted: pd.DataFrame, mock_gaia_repo
    ) -> None:
        """Test that blacklisted tasks are removed."""
        examples = prepare_examples(sample_gaia_dataframe_with_blacklisted)
        
        # Should only have 1 example (the non-blacklisted one)
        assert len(examples) == 1
        assert examples[0].task_id == "test-task-001"
        
    def test_prepare_examples_empty_dataframe(self, mock_gaia_repo) -> None:
        """Test handling of empty dataframe."""
        df = pd.DataFrame({
            "task_id": [],
            "Question": [],
            "Level": [],
            "Final answer": [],
            "file_name": [],
            "file_path": [],
            "Annotator Metadata": [],
        })
        
        examples = prepare_examples(df)
        assert examples == []


class TestRemoveBlacklistedTasks:
    """Tests for remove_blacklisted_tasks function."""
    
    def test_removes_blacklisted_tasks(
        self, sample_gaia_dataframe_with_blacklisted: pd.DataFrame
    ) -> None:
        """Test that blacklisted tasks are filtered out."""
        filtered = remove_blacklisted_tasks(sample_gaia_dataframe_with_blacklisted)
        
        assert len(filtered) == 1
        assert filtered.iloc[0]["task_id"] == "test-task-001"
        
    def test_keeps_all_valid_tasks(self, sample_gaia_dataframe: pd.DataFrame) -> None:
        """Test that valid tasks are kept."""
        filtered = remove_blacklisted_tasks(sample_gaia_dataframe)
        
        # All tasks should be kept since none are blacklisted
        assert len(filtered) == len(sample_gaia_dataframe)


class TestGAIAExampleProtocol:
    """Tests for GAIAExample protocol type checking."""
    
    def test_protocol_type_checking(self, sample_gaia_dataframe: pd.DataFrame, mock_gaia_repo) -> None:
        """Test that GAIAExample protocol provides proper type hints."""
        examples = prepare_examples(sample_gaia_dataframe)
        
        # Cast to protocol for type checking
        if TYPE_CHECKING:
            examples = cast(list["GAIAExample"], examples)
        
        # These should all work with type checking
        for ex in examples:
            _ = ex.question
            _ = ex.answer
            _ = ex.context
            _ = ex.human_steps
            _ = ex.task_id
            _ = ex.level
            _ = ex.number_of_steps
            
        # Runtime check that attributes exist
        ex = examples[0]
        assert hasattr(ex, "question")
        assert hasattr(ex, "answer")
        assert hasattr(ex, "context")
        assert hasattr(ex, "human_steps")
        assert hasattr(ex, "task_id")
        assert hasattr(ex, "level")
        assert hasattr(ex, "number_of_steps")
        
    def test_protocol_with_file_context(self, sample_gaia_dataframe: pd.DataFrame, mock_gaia_repo) -> None:
        """Test that file context is properly populated in examples."""
        examples = prepare_examples(sample_gaia_dataframe)
        
        if TYPE_CHECKING:
            examples = cast(list["GAIAExample"], examples)
        
        # Examples without files should have empty context
        assert examples[0].context == ""
        assert examples[1].context == ""
        
        # Example with file should have populated context
        assert examples[2].context.startswith("File: /app/data/gaia/files/")
        assert "abcde.txt" in examples[2].context

