#!/usr/bin/env python3
"""
Check Module Diffs Script

Compare DSPy module instructions between a saved (optimized) TaskAgentModule 
and a baseline (fresh or another saved version), displaying differences in 
a colored unified diff format.

Usage:
    python scripts/check_module_diffs.py exo/dspy_modules/compiled/task_agent/2025-10-27_21-03-38.json --base-path default
"""

import argparse
import difflib
import sys
from pathlib import Path
from typing import Dict, Optional, Literal

import dspy

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from exo.dspy_modules.task_agent_module import TaskAgentModule
from exo.route_config import RouteEnum


def load_task_agent_module(path: Optional[str | Literal['default']]) -> TaskAgentModule:
    """
    Load a TaskAgentModule from a file path or create a fresh instance.
    
    Args:
        path: Path to the JSON file containing the saved module. 
              If None, creates a fresh TaskAgentModule instance.
    
    Returns:
        TaskAgentModule instance
    """
    
    module = TaskAgentModule()

    if path is not None:
        if path == 'default':
            module = TaskAgentModule.load_default()
            print("Loaded default TaskAgentModule")
            return module
        
        if not Path(path).exists():
            raise FileNotFoundError(f"Module file not found: {path}")
        
        try:
            module.load(path)
            print(f"Loaded module from: {path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load module from {path}: {e}") from e
    else:
        print("Created fresh TaskAgentModule (baseline)")
        
    return module


def extract_all_instructions(module: TaskAgentModule) -> Dict[str, str]:
    """
    Recursively extract all instructions from TaskAgentModule submodules.
    
    Args:
        module: TaskAgentModule instance to extract instructions from
    
    Returns:
        Dictionary mapping module names to their instruction strings
    """
    instructions = {}
    
    # Helper function to safely extract instructions from a module
    def get_instructions(submodule, module_name: str) -> Optional[str]:
        try:
            # Get the predict/predictor attribute (different modules use different names)
            predict = None
            if hasattr(submodule, 'predict'):
                predict = submodule.predict
            elif hasattr(submodule, 'predictor'):
                predict = submodule.predictor
            
            # For BaseModule subclasses with ChainOfThought, instructions are in predict.predict.signature.instructions
            if predict is not None:
                
                # ChainOfThought wraps a Predict, so we need to go one level deeper
                if hasattr(predict, 'predict'):
                    inner_predict = predict.predict
                    if hasattr(inner_predict, 'signature'):
                        sig = inner_predict.signature
                        if hasattr(sig, 'instructions'):
                            return sig.instructions
                        elif hasattr(sig, '__doc__'):
                            return sig.__doc__
                
                # For Refine modules, get the first predictor's signature
                if hasattr(predict, 'predictors'):
                    predictors_list = predict.predictors()
                    if predictors_list and len(predictors_list) > 0:
                        first_predictor = predictors_list[0]
                        if hasattr(first_predictor, 'signature'):
                            sig = first_predictor.signature
                            if hasattr(sig, 'instructions'):
                                return sig.instructions
                            elif hasattr(sig, '__doc__'):
                                return sig.__doc__
                
                # Try direct signature access (for other predictor types)
                if hasattr(predict, 'signature'):
                    sig = predict.signature
                    if hasattr(sig, 'instructions'):
                        return sig.instructions
                    elif hasattr(sig, '__doc__'):
                        return sig.__doc__
            
            # For direct dspy.Predict modules
            if isinstance(submodule, dspy.Predict):
                if hasattr(submodule, 'signature'):
                    sig = submodule.signature
                    return getattr(sig, 'instructions', None) or getattr(sig, '__doc__', None)
            
            # Try accessing signature directly on the submodule itself
            if hasattr(submodule, 'signature'):
                sig = submodule.signature
                return getattr(sig, 'instructions', None) or getattr(sig, '__doc__', None)
                    
        except Exception as e:
            print(f"Warning: Could not extract instructions from {module_name}: {e}")
        
        return None
    
    # Extract from core modules
    core_modules = [
        ('reflection_module', module.reflection_module),
        ('domain_router_module', module.domain_router_module),
        ('review_final_answer_module', module.review_final_answer_module),
        ('format_final_answer_module', module.format_final_answer_module),
        ('describe_image_module', module.describe_image_module),
        ('describe_audio_module', module.describe_audio_module),
        ('describe_pdf_module', module.describe_pdf_module),
    ]
    
    for module_name, submodule in core_modules:
        instr = get_instructions(submodule, module_name)
        if instr:
            instructions[module_name] = instr
    
    # Extract from route-specific action modules
    if hasattr(module, 'routes_config') and module.routes_config:
        for route_enum, route_config in module.routes_config.items():
            if hasattr(route_config, 'action_module') and route_config.action_module:
                module_name = f"{route_enum.value}_action_module"
                instr = get_instructions(route_config.action_module, module_name)
                if instr:
                    instructions[module_name] = instr
    
    return instructions


def display_colored_diff(base_instructions: Dict[str, str], 
                        target_instructions: Dict[str, str]) -> None:
    """
    Generate and display colored unified diffs for each module's instructions.
    
    Args:
        base_instructions: Dictionary of instructions from base module
        target_instructions: Dictionary of instructions from target module
    """
    # Get all unique module names
    all_modules = sorted(set(base_instructions.keys()) | set(target_instructions.keys()))
    
    if not all_modules:
        print("\nNo instructions found in either module.")
        return
    
    differences_found = False
    
    for module_name in all_modules:
        base_instr = base_instructions.get(module_name, "")
        target_instr = target_instructions.get(module_name, "")
        
        # Skip if both are identical
        if base_instr == target_instr:
            continue
        
        differences_found = True
        
        # Print module header
        print("\n" + "=" * 80)
        print(f"MODULE: {module_name}")
        print("=" * 80 + "\n")
        
        # Handle cases where module exists in only one version
        if not base_instr:
            print(f"\033[93m[Module only exists in TARGET]\033[0m\n")
            for line in target_instr.splitlines():
                print(f"\033[92m+ {line}\033[0m")
            continue
        
        if not target_instr:
            print(f"\033[93m[Module only exists in BASE]\033[0m\n")
            for line in base_instr.splitlines():
                print(f"\033[91m- {line}\033[0m")
            continue
        
        # Generate unified diff
        diff = difflib.unified_diff(
            base_instr.splitlines(keepends=False),
            target_instr.splitlines(keepends=False),
            fromfile='BASE',
            tofile='TARGET',
            lineterm=''
        )
        
        # Display with colors
        for line in diff:
            if line.startswith('+++') or line.startswith('---'):
                # File headers in bold
                print(f"\033[1m{line}\033[0m")
            elif line.startswith('@@'):
                # Diff location in cyan
                print(f"\033[96m{line}\033[0m")
            elif line.startswith('+'):
                # Additions in green
                print(f"\033[92m{line}\033[0m")
            elif line.startswith('-'):
                # Deletions in red
                print(f"\033[91m{line}\033[0m")
            else:
                # Context lines
                print(line)
    
    if not differences_found:
        print("\n" + "=" * 80)
        print("No differences found between modules!")
        print("=" * 80)


def main() -> int:
    """
    Main entry point for the check_module_diffs script.
    
    Returns:
        Exit code (0 for success, non-zero for error)
    """
    parser = argparse.ArgumentParser(
        description='Compare DSPy TaskAgentModule instructions between saved versions',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare target against fresh baseline
  python scripts/check_module_diffs.py data/compiled_dspy_modules/task_agent/20250115_120000.json
  
  # Compare two saved versions
  python scripts/check_module_diffs.py target.json --base-path baseline.json
        """
    )
    
    parser.add_argument(
        'target_path',
        type=str,
        help='Path to the target (optimized) TaskAgentModule JSON file, "default" to load current default, or None to create fresh instance'
    )
    
    parser.add_argument(
        '--base-path',
        type=str,
        default=None,
        help='Path to the base TaskAgentModule JSON file, "default" to load current default, or None to create fresh instance'
    )
    
    args = parser.parse_args()
    
    try:
        # Load modules
        print("\n" + "=" * 80)
        print("LOADING MODULES")
        print("=" * 80 + "\n")
        
        base_module = load_task_agent_module(args.base_path)
        target_module = load_task_agent_module(args.target_path)
        
        # Extract instructions
        print("\n" + "=" * 80)
        print("EXTRACTING INSTRUCTIONS")
        print("=" * 80 + "\n")
        
        base_instructions = extract_all_instructions(base_module)
        target_instructions = extract_all_instructions(target_module)
        
        print(f"Found {len(base_instructions)} modules in BASE")
        print(f"Found {len(target_instructions)} modules in TARGET")
        
        # Display diffs
        print("\n" + "=" * 80)
        print("INSTRUCTION DIFFERENCES")
        print("=" * 80)
        
        display_colored_diff(base_instructions, target_instructions)
        
        print("\n" + "=" * 80)
        print("COMPARISON COMPLETE")
        print("=" * 80 + "\n")
        
        return 0
        
    except Exception as e:
        print(f"\n\033[91mError: {e}\033[0m\n", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())

