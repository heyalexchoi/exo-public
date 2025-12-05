"""
Tool parsing and filtering utilities for the GAIA dataset.

This module provides functions to:
- Parse tool requirements from task metadata
- Filter tasks by required tools
- Identify tasks that require specific tool categories (e.g., video, web browser)
"""

import re
import pandas as pd
from typing import List, Set, Dict, Optional
import logging

logger = logging.getLogger(__name__)

# Tool overrides for specific tasks (patches for flawed source data)
TOOL_OVERRIDES: Dict[str, List[str]] = {
    # Add task_id -> tool list mappings here to override detected tools
    # Example: 'task_123': ['web_browser', 'calculator'],
    '305ac316-eef6-4446-960a-92d80d542f82': ['wikipedia', 'web_browser', 'search_engine'],
    '5a0c1adf-205e-4841-a666-7c3ef95def9d': ['wikipedia', 'web_browser', 'search_engine'],
    'cf106601-ab4f-4af9-b045-5295fe67b37d': ['wikipedia', 'web_browser', 'search_engine'],
}

# Standard tool categories for normalization
TOOL_CATEGORIES = {
    'computer_vision': ['image recognition', 'ocr', 'computer vision', 'color recognition', 
                       'image processing', 'image search', 'text from images', 'extract text from images'],
    'python': ['python', 'python compiler', 'python ide'],
    'video': ['youtube', 'video'],
    'none': ['none', 'no tools required'],
    'google_maps': ['google maps', 'access to google maps'],
    'calculator': ['calculator'],
    'pdf_reader': ['pdf'],
    'web_browser': ['web browser'],
    'microsoft_excel': ['excel', 'xlsx', 'csv', 'spreadsheet'],
    'search_engine': ['search engine', 'google search'],
    'wikipedia': ['wikipedia'],
    'audio': ['audio'],
    'file': ['file'],
}


def extract_tools(tools_str: Optional[str]) -> List[str]:
    """
    Extract and normalize tool names from a tools string.
    
    Args:
        tools_str: Raw tools string from task metadata
        
    Returns:
        List of normalized tool names
        
    Example:
        >>> extract_tools("1. Web browser 2. Calculator 3. None")
        ['web_browser', 'calculator', 'none']
    """
    if not tools_str or not isinstance(tools_str, str):
        return []
    
    # First attempt to split by numbered items pattern
    # Split by numbers (1., 2., etc.) followed by optional whitespace and any number of newlines
    tools = re.split(r'\d+\.\s*(?:\n\s*)*', tools_str)
    
    # If we only got a single item (no numbered list detected), try other splitting methods
    if len(tools) <= 1:
        if '\n\n' in tools_str:
            # Try splitting by double newlines if they exist
            tools = re.split(r'\n\s*\n', tools_str)
        elif '\n' in tools_str:
            # If no double newlines but single newlines exist, split by single newlines
            tools = re.split(r'\n', tools_str)
    
    # Process each tool string
    cleaned_tools = []
    for tool in tools:
        # Skip empty strings
        if not tool.strip():
            continue
            
        tool = tool.strip().lower()
        
        # Remove 'a ' prefix if present at the beginning
        if tool.startswith('a '):
            tool = tool[2:]
            
        # Consolidate tool strings into standardized categories
        # Order matters - more specific patterns should come first
        # Return the dict key as the canonical tool name
        if any(term in tool for term in TOOL_CATEGORIES['computer_vision']):
            tool = 'computer_vision'
        elif any(term in tool for term in TOOL_CATEGORIES['python']):
            tool = 'python'
        elif any(term in tool for term in TOOL_CATEGORIES['video']):
            tool = 'video'
        elif any(term in tool for term in TOOL_CATEGORIES['none']):
            tool = 'none'
        elif any(term in tool for term in TOOL_CATEGORIES['google_maps']):
            tool = 'google_maps'
        elif 'calculator' in tool:
            tool = 'calculator'
        elif 'pdf' in tool:
            tool = 'pdf_reader'
        elif 'web browser' in tool:
            tool = 'web_browser'
        elif any(term in tool for term in TOOL_CATEGORIES['microsoft_excel']):
            tool = 'microsoft_excel'
        elif any(term in tool for term in TOOL_CATEGORIES['search_engine']):
            tool = 'search_engine'
        elif 'wikipedia' in tool:
            tool = 'wikipedia'
        elif 'audio' in tool:
            tool = 'audio'
        elif 'file' in tool:
            tool = 'file'
            
        # Add non-empty tools to the result
        if tool:
            cleaned_tools.append(tool)
            
    return cleaned_tools


def detect_tools_from_content(df: pd.DataFrame, search_terms: Dict[str, List[str]]) -> pd.DataFrame:
    """
    Detect additional tools by searching question and steps content for specific terms.
    
    Args:
        df: DataFrame with 'Question' and 'Annotator Metadata' columns
        search_terms: Dictionary mapping tool names to lists of search terms to search for
        
    Returns:
        DataFrame with additional detected tools added to existing tool lists
        
    Example:
        >>> search_terms = {
        ...     'wikipedia': ['wikipedia', 'wiki'],
        ...     'arxiv': ['arxiv', 'arXiv']
        ... }
        >>> detect_tools_from_content(df, search_terms)
    """
    df_copy = df.copy()
    
    def search_content_for_tools(row) -> List[str]:
        """Search question and steps for tool-related terms (case insensitive)."""
        detected_tools = []
        
        # Get question text (case insensitive)
        question = str(row.get('question', '')).lower()
        
        # Get steps text from annotator metadata (case insensitive)
        steps = ''
        annotator_metadata = row.get('Annotator Metadata')
        if isinstance(annotator_metadata, dict):
            steps_data = annotator_metadata.get('Steps', '')
            if steps_data:
                steps = str(steps_data).lower()
        
        # Combine question and steps text for searching
        combined_text = f"{question} {steps}"
        
        # Search for each tool's terms (case insensitive matching)
        for tool_name, terms in search_terms.items():
            if any(term.lower() in combined_text for term in terms):
                detected_tools.append(tool_name)
                
        return detected_tools
    
    # Detect tools from content
    df_copy['Content_Detected_Tools'] = df_copy.apply(search_content_for_tools, axis=1)
    
    return df_copy


def extract_tools_from_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract tools from the 'Annotator Metadata' column and add as new columns.
    Also detects additional tools by analyzing question and steps content.
    
    Args:
        df: DataFrame with 'Annotator Metadata' column containing tool information
        
    Returns:
        DataFrame with added 'Tools', 'Tool_Cleaned', and content-detected tools columns
    """
    df_copy = df.copy()
    
    # Extract 'Tools' from the nested 'Annotator Metadata' dictionary
    df_copy['Tools'] = df_copy['Annotator Metadata'].apply(
        lambda x: x.get('Tools') if isinstance(x, dict) else None
    )
    
    # Clean and extract tools from metadata
    df_copy['Tool_Cleaned'] = df_copy['Tools'].apply(extract_tools)
    
    # Define search terms for content-based tool detection
    content_search_terms = {
        'wikipedia': ['wikipedia', 'wiki'],
        'arxiv': ['arxiv', 'arXiv']
    }
    
    # Detect additional tools from content
    df_with_content_tools = detect_tools_from_content(df_copy, content_search_terms)
    
    # Merge content-detected tools with existing tool lists
    def merge_tool_lists(row) -> List[str]:
        """Combine tools from metadata and content detection."""
        metadata_tools = row.get('Tool_Cleaned', []) or []
        content_tools = row.get('Content_Detected_Tools', []) or []
        
        # Combine and deduplicate
        combined_tools = list(set(metadata_tools + content_tools))
        return combined_tools
    
    df_with_content_tools['Tool_Cleaned'] = df_with_content_tools.apply(merge_tool_lists, axis=1)
    
    # Apply hardcoded tool overrides for specific tasks
    df_with_content_tools['Tool_Cleaned'] = df_with_content_tools.apply(
        lambda row: TOOL_OVERRIDES.get(row['task_id'], row['Tool_Cleaned']), 
        axis=1
    )
    
    return df_with_content_tools


def explode_tools_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Explode the Tool_Cleaned column to create one row per tool per task.
    
    Args:
        df: DataFrame with 'Tool_Cleaned' column (list of tools per task)
        
    Returns:
        DataFrame with one row per tool per task, excluding empty tools
    """
    exploded_df = df.explode('Tool_Cleaned')
    filtered_df = exploded_df[exploded_df['Tool_Cleaned'].notna() & (exploded_df['Tool_Cleaned'] != '')]
    return pd.DataFrame(filtered_df)


def get_tasks_requiring_tools(df: pd.DataFrame, required_tools: List[str], 
                             exact_match: bool = False) -> pd.DataFrame:
    """
    Filter tasks that require specific tools.
    
    Args:
        df: DataFrame with task data and tool information
        required_tools: List of tool names to filter by
        exact_match: If True, task must require exactly these tools and no others.
                    If False, task must require at least these tools.
        
    Returns:
        Filtered DataFrame containing only tasks that meet the tool requirements
    """
    df_with_tools = extract_tools_from_dataframe(df)
    
    if exact_match:
        # Task must have exactly the required tools (and no others)
        mask = df_with_tools['Tool_Cleaned'].apply(
            lambda tools: set(tools) == set(required_tools) if tools else False
        )
    else:
        # Task must have at least the required tools
        mask = df_with_tools['Tool_Cleaned'].apply(
            lambda tools: set(required_tools).issubset(set(tools)) if tools else False
        )
    
    filtered_df = df_with_tools.loc[mask].copy()
    return pd.DataFrame(filtered_df)


def get_tasks_requiring_tool(df: pd.DataFrame, tool: str) -> pd.DataFrame:
    """
    Filter tasks that require a specific tool.
    
    Args:
        df: DataFrame with task data and tool information  
        tool: Tool name to filter by
        
    Returns:
        Filtered DataFrame containing only tasks that require the specified tool
    """
    return get_tasks_requiring_tools(df, [tool], exact_match=False)


def get_video_requiring_tasks(df: pd.DataFrame) -> List[str]:
    """
    Get task IDs of tasks that require video tools.
    
    Args:
        df: DataFrame with task data and tool information
        
    Returns:
        List of task IDs that require video tools
    """
    video_tasks_df = get_tasks_requiring_tool(df, 'video')
    return video_tasks_df['task_id'].tolist()


def get_tool_usage_stats(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    Get comprehensive tool usage statistics.
    
    Args:
        df: DataFrame with task data and tool information
        
    Returns:
        Dictionary with tool usage statistics including:
        - overall: proportion of tasks using each tool
        - by_level: proportion of tasks using each tool by difficulty level
    """
    df_with_tools = extract_tools_from_dataframe(df)
    exploded_df = explode_tools_dataframe(df_with_tools)
    
    # Create task-tool matrix (unique task-tool pairs)
    task_tool_matrix = exploded_df[['task_id', 'Level', 'Tool_Cleaned']].drop_duplicates()
    
    # Overall tool usage
    total_tasks = len(df_with_tools['task_id'].unique())
    overall_usage = task_tool_matrix.groupby('Tool_Cleaned').size() / total_tasks
    
    # Tool usage by level
    level_usage = {}
    unique_levels = df_with_tools['Level'].unique()
    for level in unique_levels:
        level_tasks = df_with_tools[df_with_tools['Level'] == level]
        level_task_tool_matrix = task_tool_matrix[task_tool_matrix['Level'] == level]
        task_id_series = pd.Series(level_tasks['task_id'])
        total_level_tasks = len(task_id_series.unique())
        if total_level_tasks > 0:
            level_tool_df = pd.DataFrame(level_task_tool_matrix)
            level_tool_counts = level_tool_df.groupby('Tool_Cleaned').size()
            level_usage[level] = (level_tool_counts / total_level_tasks).to_dict()
    
    return {
        'overall': overall_usage.to_dict(),
        'by_level': level_usage
    }


def filter_tasks_by_tool_combination(df: pd.DataFrame, 
                                   include_tools: Optional[List[str]] = None,
                                   exclude_tools: Optional[List[str]] = None,
                                   exact_tools: Optional[List[str]] = None,
                                   whitelist_tools: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Advanced filtering of tasks by tool combinations.
    
    Args:
        df: DataFrame with task data and tool information
        include_tools: Tools that must be present (at least these)
        exclude_tools: Tools that must not be present  
        exact_tools: Exact set of tools required (no more, no less)
        whitelist_tools: Only allow tasks that use tools from this whitelist (filters out tasks with any non-whitelisted tools)
        
    Returns:
        Filtered DataFrame
        
    Example:
        # Tasks that require web search and web browsing only
        filter_tasks_by_tool_combination(df, exact_tools=['search engine', 'web browser'])
        
        # Tasks that require web search but not video
        filter_tasks_by_tool_combination(df, include_tools=['search engine'], exclude_tools=['video'])
        
        # Tasks that only use tools from the whitelist
        filter_tasks_by_tool_combination(df, whitelist_tools=['search engine', 'web browser', 'calculator'])
        
        # Tasks that must include web search AND only use whitelisted tools
        filter_tasks_by_tool_combination(df, include_tools=['search engine'], whitelist_tools=['search engine', 'web browser'])
    """
    df_with_tools = extract_tools_from_dataframe(df)
    
    if exact_tools is not None:
        return get_tasks_requiring_tools(df_with_tools, exact_tools, exact_match=True)
    
    mask = pd.Series([True] * len(df_with_tools), index=df_with_tools.index)
    
    if include_tools:
        include_mask = df_with_tools['Tool_Cleaned'].apply(
            lambda tools: set(include_tools).issubset(set(tools)) if tools else False
        )
        mask = mask & include_mask
    
    if exclude_tools:
        exclude_mask = df_with_tools['Tool_Cleaned'].apply(
            lambda tools: not any(tool in tools for tool in exclude_tools) if tools else True
        )
        mask = mask & exclude_mask
    
    if whitelist_tools:
        # Filter out tasks that use any tools not in the whitelist
        whitelist_mask = df_with_tools['Tool_Cleaned'].apply(
            lambda tools: all(tool in whitelist_tools for tool in tools) if tools else True
        )
        mask = mask & whitelist_mask
    
    filtered_df = df_with_tools.loc[mask].copy()
    return pd.DataFrame(filtered_df)
