"""Git utilities for capturing repository metadata."""

import subprocess
from typing import Optional


def get_git_commit(repo_path: str = "/app") -> str:
    """
    Get the current git commit hash.
    
    Args:
        repo_path: Path to the git repository. Defaults to "/app".
        
    Returns:
        The full git commit hash, or "unknown" if unable to retrieve.
        
    Examples:
        >>> commit = get_git_commit()
        >>> len(commit) == 40 or commit == "unknown"
        True
    """
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            cwd=repo_path,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()
        return commit
    except Exception:
        return "unknown"


def get_git_branch(repo_path: str = "/app") -> str:
    """
    Get the current git branch name.
    
    Args:
        repo_path: Path to the git repository. Defaults to "/app".
        
    Returns:
        The current git branch name, or "unknown" if unable to retrieve.
        
    Examples:
        >>> branch = get_git_branch()
        >>> isinstance(branch, str)
        True
    """
    try:
        branch = subprocess.check_output(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
            cwd=repo_path,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()
        return branch
    except Exception:
        return "unknown"


def get_git_info(repo_path: str = "/app") -> dict[str, str]:
    """
    Get comprehensive git repository information.
    
    Args:
        repo_path: Path to the git repository. Defaults to "/app".
        
    Returns:
        Dictionary containing:
            - commit: Full commit hash
            - commit_short: Short commit hash (7 chars)
            - branch: Current branch name
            - dirty: "true" if there are uncommitted changes, "false" otherwise
            
    Examples:
        >>> info = get_git_info()
        >>> 'commit' in info and 'branch' in info
        True
    """
    commit = get_git_commit(repo_path)
    branch = get_git_branch(repo_path)
    
    # Get short commit hash
    commit_short = commit[:7] if commit != "unknown" else "unknown"
    
    # Check if working directory is dirty
    dirty = "unknown"
    try:
        subprocess.check_output(
            ['git', 'diff-index', '--quiet', 'HEAD', '--'],
            cwd=repo_path,
            stderr=subprocess.DEVNULL
        )
        dirty = "false"
    except subprocess.CalledProcessError:
        # Non-zero exit means there are changes
        dirty = "true"
    except Exception:
        dirty = "unknown"
    
    return {
        "commit": commit,
        "commit_short": commit_short,
        "branch": branch,
        "dirty": dirty,
    }


