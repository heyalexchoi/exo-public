"""

CLI Usage:
python -m gaia.dataset.loader --levels 1 2 3 --tools_whitelist web_browser search_engine none
> train 12, val 21

python -m gaia.dataset.loader --levels 1 --tools_whitelist none
> train 1, val 6

python -m gaia.dataset.loader --levels 1 --tools_whitelist web_browser search_engine
> train 5, val 5

python -m gaia.dataset.loader --levels 2 --tools_whitelist web_browser search_engine
> train 5, val 8


Minimal GAIA benchmark dataset loader.

In [6]: gaia_df.columns
Out[6]: 
Index(['task_id', 'Question', 'Level', 'Final answer', 'file_name',
       'file_path', 'Annotator Metadata'],
      dtype='object')


In [15]: test.value_counts('Level')/len(test)
Out[15]: 
Level
2    0.528239
1    0.308970
3    0.162791

In [3]: val.value_counts('Level')
Out[3]: 
Level
2    86
1    53
3    26

In [12]: val.value_counts('Level')/len(val)
Out[12]: 
Level
2    0.521212
1    0.321212
3    0.157576
Name: count, dtype: float64

"""
import argparse
import os
from typing import Dict, Optional, List, Tuple, Protocol, TYPE_CHECKING, cast
import datasets
import pandas as pd
from huggingface_hub import login, snapshot_download
import dspy
import shutil
import logging

from .tools import (
    get_video_requiring_tasks,
    get_tasks_requiring_tools,
    filter_tasks_by_tool_combination,
    extract_tools_from_dataframe,
    get_tool_usage_stats,
    TOOL_CATEGORIES,
    explode_tools_dataframe,
)

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    # Protocol for type checking GAIA examples
    # This provides IDE autocomplete and type checking without subclassing issues
    class GAIAExample(Protocol):
        """
        Type protocol for GAIA dataset examples.
        
        This protocol defines the expected attributes of GAIA examples for type checking,
        allowing strict type validation while maintaining full compatibility with DSPy
        optimizers (which expect List[dspy.Example]).
        
        Input fields (marked via with_inputs):
            question: The question to answer
            context: File path when there's an accompanying file, otherwise empty string
            task_id: Unique identifier for the task
            level: Difficulty level (1-3)
            number_of_steps: Expected number of steps to solvel
            answer: The correct answer
            human_steps: Human-annotated solution steps
        """
        question: str
        context: str
        answer: str
        human_steps: str
        task_id: str
        level: int
        number_of_steps: int

requires_video = [
    "9d191bce-651d-4746-be2d-7ef8ecadb9c2", 
    "a1e91b78-d3d8-4675-bb8d-62741b4b68a6",
    "0383a3ee-47a7-41a4-b493-519bdefe0488",
    "20194330-9976-4043-8632-f8485c6c71b2",
    "8b3379c0-0981-4f5b-8407-6444610cb212",
    # "05407167-39ec-4d3a-a234-73a9120c325d", # this one is a gif
    "7a4a336d-dcfa-45a0-b014-824c7619e8de",
    "0512426f-4d28-49f0-be77-06d05daec096",
    "00d579ea-0889-4fd9-a771-2c8d79835c8d",
    "8131e2c0-0083-4265-9ce7-78c2d568425d",
]

bad_questions = [
    "dc22a632-937f-4e6a-b72f-ba0ff3f5ff97", # cheap eats website is gone
]

ANSWER_OVERRIDES = {
    '7dd30055-0198-452e-8c25-f73dbe27dcb8': '1.46',
    'ded28325-3447-4c56-860f-e497d6fb3577': 'Picnic is in Polybius Plaza.',
}

BLACKLIST_TASK_IDS = [
    *requires_video,
    *bad_questions,
]

def load_dataset(
    split: str = "validation", 
    token: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load the GAIA benchmark dataset using the October 2025 recommended approach.
    
    Uses snapshot_download to download the entire repository first, then loads
    from the local Parquet files. This approach is compatible with HF datasets 4.x
    where code-based dataset loaders are deprecated.
    
    Args:
        split: Dataset split to load ("train", "validation", or "test")
        token: Optional Hugging Face Hub token (can also be set via HF_TOKEN env var)
        
    Returns:
        The loaded dataset as a pandas DataFrame
    """
    # Login to HF Hub if credentials provided
    if token or os.getenv("HF_TOKEN"):
        login(token or os.getenv("HF_TOKEN"))
    
    # Download the entire dataset repository using snapshot_download
    # This is the recommended approach as of October 2025
    # HF libraries automatically use HF_HOME env var or default cache location
    data_dir = snapshot_download(
        repo_id="gaia-benchmark/GAIA",
        repo_type="dataset",
    )
    
    # Load the dataset from the downloaded directory
    ds = datasets.load_dataset(
        data_dir,
        name="2023_all",
        split=split,
    )
    
    # Convert to pandas DataFrame
    df = pd.DataFrame(ds) # type: ignore
        
    return df


def filter_by_level(df: pd.DataFrame, levels: List[int]) -> pd.DataFrame:
    """Filter dataset by difficulty levels."""
    # Convert Level column to int to handle potential type mismatches
    # The Level column is stored as strings/objects in the dataset
    df_copy = df.copy()
    df_copy['Level'] = df_copy['Level'].astype(int)
    return pd.DataFrame(df_copy[df_copy['Level'].isin(levels)]).reset_index(drop=True)


def get_static_train_val_split() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Get a static train/val split of the validation dataset.
    """
    full_val_df = load_dataset(split="validation")
    train, val = stratified_train_val_split(df=full_val_df, train_ratio=0.5, seed=42)
    return train, val


def stratified_train_val_split(
    df: pd.DataFrame,
    train_ratio: float = 0.5,
    seed: int = 42,
    level_col: str = "Level",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a deterministic, seeded train/val split stratified by level.

    The split is performed independently within each value of ``level_col`` to
    preserve class proportions across train and validation sets. Shuffling per
    level uses the provided ``seed`` to ensure determinism.

    Args:
        df: Input DataFrame containing a ``level_col`` column.
        train_ratio: Proportion of samples to include in the train split (0-1).
        seed: Random seed used for deterministic shuffling.
        level_col: Column name to stratify by (default: "Level").

    Returns:
        Tuple of (train_df, val_df) as pandas DataFrames.

    Raises:
        KeyError: If ``level_col`` is not present in ``df``.
        ValueError: If ``train_ratio`` is not in the open interval (0, 1).

    Example:
        >>> train_df, val_df = stratified_train_val_split(df)
        >>> len(train_df) + len(val_df) == len(df)
        True
    """
    if level_col not in df.columns:
        raise KeyError(f"Column '{level_col}' not found in DataFrame.")
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be in the open interval (0, 1).")

    df_copy = df.copy()
    # Normalize level column to int to avoid type mismatches
    df_copy[level_col] = df_copy[level_col].astype(int)

    train_parts: List[pd.DataFrame] = []
    val_parts: List[pd.DataFrame] = []

    # Stratify by level
    for _, group in df_copy.groupby(level_col, sort=True):
        # Deterministic shuffle within the group
        shuffled = group.sample(frac=1.0, random_state=seed)
        n = len(shuffled)
        n_train = int(round(n * train_ratio))
        # Boundaries to avoid slicing issues for tiny groups
        n_train = max(0, min(n, n_train))

        train_parts.append(shuffled.iloc[:n_train])
        val_parts.append(shuffled.iloc[n_train:])

    train_df = (
        pd.concat(train_parts, axis=0).reset_index(drop=True)
        if train_parts
        else df_copy.iloc[0:0].copy()
    )
    val_df = (
        pd.concat(val_parts, axis=0).reset_index(drop=True)
        if val_parts
        else df_copy.iloc[0:0].copy()
    )

    return train_df, val_df

def remove_blacklisted_tasks(df: pd.DataFrame) -> pd.DataFrame:
    """Remove blacklisted tasks from the dataset."""
    mask = ~df["task_id"].isin(BLACKLIST_TASK_IDS)
    return df.loc[mask].copy()

def prepare_examples(df: pd.DataFrame) -> List[dspy.Example]:
    """
    Convert DataFrame to typed GAIA examples.
    
    Downloads the GAIA dataset repository (cached) to access attachment files locally.
    Files are copied to /app/data/gaia/files/ for easier access.
    
    Args:
        df: DataFrame with GAIA dataset rows
        
    Returns:
        List of dspy.Example objects. Each example has these attributes:
        
        Input fields (marked via with_inputs):
            - question (str): The question to answer
            - context (str): File context if there's an accompanying file, otherwise empty
            - task_id (str): Unique identifier for the task
            - level (int): Difficulty level (1-3)
            - number_of_steps (int): Expected number of steps to solve
            
        Output fields:
            - answer (str): The correct answer
            - human_steps (str): Human-annotated solution steps
            
    Note:
        For type-safe attribute access, cast to GAIAExample protocol:
        `if TYPE_CHECKING: examples = cast(List[GAIAExample], examples)`
    """
    examples: List[dspy.Example] = []
    logger.info("removing blacklisted tasks")
    df = remove_blacklisted_tasks(df)
    
    # Get the dataset repository directory (cached by HuggingFace)
    # snapshot_download downloads the entire repo including all attachment files
    data_dir = snapshot_download(
        repo_id="gaia-benchmark/GAIA",
        repo_type="dataset",
    )
    
    for _, row in df.iterrows():
        task_id: str = row.get("task_id") or ""
        question: str = str(row.get('Question', ''))
        
        # Use override answer if available, otherwise use dataset answer
        if task_id in ANSWER_OVERRIDES:
            answer = ANSWER_OVERRIDES[task_id]
            logger.debug(f"Using override answer for task {task_id}")
        else:
            answer = str(row.get('Final answer', ''))
        annotator_metadata: dict = row.get("Annotator Metadata", {}) or {}
        human_steps: str = annotator_metadata.get("Steps", "")
        number_of_steps = annotator_metadata.get("Number of steps", "")
        try:
            number_of_steps = int(number_of_steps)
        except ValueError:
            logger.warning(f"task {task_id} Number of steps is not an integer: {number_of_steps}")
            number_of_steps = 20

        context: str = ""
        
        # Convert Level to int (stored as string in dataset)
        level_raw = row.get("Level", 1) or 1
        level: int = int(level_raw)

        file_path: str = row.get("file_path", "") or ""
        file_name: str = row.get("file_name", "") or ""

        # Copy the file to data/gaia/files/{short_id}.{extension} where {short_id} is first 5 digits of uuid filename
        if file_path:
            # Construct the full path to the file in the downloaded repository
            # file_path contains relative path like "2023/validation/xyz.pdf"
            source_file_path = os.path.join(data_dir, file_path)
            
            gaia_files_dir = "/app/data/gaia/files"
            short_id = file_name[:5]
            extension = file_name.split(".")[-1]
            os.makedirs(gaia_files_dir, exist_ok=True)
            new_file_path = f"{gaia_files_dir}/{short_id}.{extension}"
            shutil.copy(source_file_path, new_file_path)
            context = f"File: {new_file_path}."

        example = dspy.Example(
            question=question,
            context=context,
            answer=answer,
            human_steps=human_steps,
            task_id=task_id,
            level=level,
            number_of_steps=number_of_steps,
        ).with_inputs(
            "question", 
            "context",
            "task_id",
            "level",
            "number_of_steps",
            )
        examples.append(example)
    
    if TYPE_CHECKING:
        typed_examples = cast(list[GAIAExample], examples)
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--tools_whitelist", type=str, nargs="+", choices=list(TOOL_CATEGORIES.keys()),
        help="Whitelist of allowed tools"
    )
    parser.add_argument("--include_tools", type=str, nargs="+", choices=list(TOOL_CATEGORIES.keys()),
        help="Tools that must be present for tasks to be included"
    )

    args = parser.parse_args()
    
    train, val = get_static_train_val_split()
    train = filter_by_level(train, args.levels)
    val = filter_by_level(val, args.levels)
    
    if args.tools_whitelist:
        train = filter_tasks_by_tool_combination(train, whitelist_tools=args.tools_whitelist)
        val = filter_tasks_by_tool_combination(val, whitelist_tools=args.tools_whitelist)
    
    if args.include_tools:
        train = filter_tasks_by_tool_combination(train, include_tools=args.include_tools)
        val = filter_tasks_by_tool_combination(val, include_tools=args.include_tools)
    
    train = remove_blacklisted_tasks(train)
    val = remove_blacklisted_tasks(val)

    def print_dataset(df: pd.DataFrame, name: str):
        # Tool_Cleaned
        print(f"\nNumber of matching tasks in {name}: {len(df)}")
        print("\nvalue counts by level:")
        print(df[['Level']].value_counts())

        print("\nvalue counts by tool:")
        exploded = explode_tools_dataframe(df)
        print(exploded[['Tool_Cleaned']].value_counts())

    print_dataset(train, "train")
    print_dataset(val, "val")

if __name__ == "__main__":
    main()
