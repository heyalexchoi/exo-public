#!/usr/bin/env python3
"""
Recover optimized program from GEPA state after a crash.

GEPA saves optimization state to gepa_state.bin which contains:
- program_candidates: List of instruction sets (dict of predictor_name -> instruction_string)
- prog_candidate_val_subscores: List of dicts with per-example validation scores
- Other optimization metadata

This script:
1. Loads the gepa_state.bin file
2. Extracts the BEST performing program candidate (or a specified index)
3. Auto-detects and loads the latest compiled task_agent module as base
4. Merges GEPA's optimized instructions into the module
5. Saves to compiled/task_agent/ with timestamp from GEPA run

USAGE:
------
# Auto-recover from most recent GEPA run (uses best scoring program):
python scripts/recover_gepa_program.py

# Specify GEPA state file and program index:
python scripts/recover_gepa_program.py \
    --gepa-state /app/data/logs/gaia/optimize/GAIA_OPTIMIZE_2025-10-27_21-03-38/gepa_state.bin \
    --program-index 5

# Specify custom output location:
python scripts/recover_gepa_program.py \
    --gepa-state /path/to/gepa_state.bin \
    --output /app/data/compiled_modules/my_recovered.json

# Use a different base module (default: auto-detects latest):
python scripts/recover_gepa_program.py \
    --base-module /app/exo/dspy_modules/compiled/task_agent/2025-10-20_17-40-23.json

NOTES:
------
- GEPA format: {"predictor.name": "instruction_string"}
- DSPy format: {"predictor.name": {"traces": [], "train": [], "demos": [], "signature": {...}, "lm": {...}}}
- This script bridges the gap by merging GEPA instructions into full DSPy structure
- Default output uses the GEPA run's timestamp in the filename
"""

import json
import pickle
import os
import re
from pathlib import Path
from typing import Optional


def find_latest_gepa_state() -> Optional[str]:
    """Find the most recent gepa_state.bin file."""
    logs_dir = Path("/app/data/logs/gaia/optimize")
    if not logs_dir.exists():
        return None
    
    gepa_states = list(logs_dir.rglob("gepa_state.bin"))
    if not gepa_states:
        return None
    
    # Sort by modification time
    latest = max(gepa_states, key=lambda p: p.stat().st_mtime)
    return str(latest)


def extract_timestamp_from_path(gepa_state_path: str) -> Optional[str]:
    """Extract timestamp from GEPA log directory path."""
    match = re.search(r'GAIA_OPTIMIZE_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', gepa_state_path)
    if match:
        return match.group(1)
    return None


def recover_gepa_program(
    gepa_state_path: str,
    output_path: Optional[str] = None,
    base_module_path: Optional[str] = None,
    program_index: Optional[int] = None,
) -> str:
    """
    Recover a GEPA-optimized program by merging instructions into full DSPy structure.
    
    Args:
        gepa_state_path: Path to gepa_state.bin file
        output_path: Where to save the recovered program (default: auto-generate from timestamp)
        base_module_path: Path to base module to merge into (default: latest compiled)
        program_index: Which program to recover (default: best scoring program)
        
    Returns:
        Path to the saved recovered program
    """
    
    # Load GEPA state
    print(f"Loading GEPA state from: {gepa_state_path}")
    with open(gepa_state_path, 'rb') as f:
        gepa_state = pickle.load(f)
    
    # Calculate validation scores from subscores (new GEPA format)
    # prog_candidate_val_subscores is a list of dicts: [{example_id: score, ...}, ...]
    prog_subscores = gepa_state['prog_candidate_val_subscores']
    val_scores = [sum(subscores.values()) for subscores in prog_subscores]
    
    print(f"Found {len(val_scores)} program candidates")
    for i, score in enumerate(val_scores):
        print(f"  Candidate {i}: total_score={score:.3f}")
    
    # Find best program if not specified
    if program_index is None:
        program_index = val_scores.index(max(val_scores))
        print(f"\nAuto-selected best program: #{program_index} (score: {val_scores[program_index]:.3f})")
    else:
        print(f"\nUsing specified program: #{program_index} (score: {val_scores[program_index]:.3f})")
    
    # Get the GEPA candidate (full program instructions)
    gepa_candidate = gepa_state['program_candidates'][program_index]
    print(f"GEPA candidate has {len(gepa_candidate)} predictor instructions")
    
    # Load base module
    if base_module_path is None:
        # Find the latest compiled module to use as base
        compiled_dir = Path("/app/exo/dspy_modules/compiled/task_agent")
        if compiled_dir.exists():
            json_files = list(compiled_dir.glob("*.json"))
            if json_files:
                # Sort by modification time and get the latest
                base_module_path = str(max(json_files, key=lambda p: p.stat().st_mtime))
                print(f"Auto-selected latest base module: {base_module_path}")
            else:
                raise FileNotFoundError(f"No compiled modules found in {compiled_dir}")
        else:
            raise FileNotFoundError(f"Compiled module directory not found: {compiled_dir}")
    
    print(f"\nLoading base module from: {base_module_path}")
    with open(base_module_path) as f:
        module_state = json.load(f)
    
    print(f"Base module has {len(module_state) - 1} predictors (+ metadata)")
    
    # Merge GEPA instructions into the module state
    print("\nMerging GEPA instructions...")
    updated_count = 0
    for predictor_name, instruction_text in gepa_candidate.items():
        if predictor_name in module_state:
            module_state[predictor_name]['signature']['instructions'] = instruction_text
            updated_count += 1
            print(f"  ✓ {predictor_name}")
        else:
            print(f"  ⚠ Not found in base module: {predictor_name}")
    
    # Update metadata
    if 'metadata' not in module_state:
        module_state['metadata'] = {}
    
    module_state['metadata']['recovered_from_gepa'] = gepa_state_path
    module_state['metadata']['gepa_program_index'] = program_index
    module_state['metadata']['gepa_validation_score'] = val_scores[program_index]
    module_state['metadata']['base_module'] = base_module_path
    
    # Determine output path
    if output_path is None:
        timestamp = extract_timestamp_from_path(gepa_state_path)
        if timestamp:
            output_path = f"/app/exo/dspy_modules/compiled/task_agent/{timestamp}.json"
        else:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            output_path = f"/app/exo/dspy_modules/compiled/task_agent/{timestamp}_recovered.json"
    
    # Save
    print(f"\nSaving to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(module_state, f, indent=2, ensure_ascii=False)
    
    # Summary
    print("\n" + "=" * 60)
    print("✓ SUCCESS!")
    print("=" * 60)
    print(f"Updated {updated_count} predictors")
    print(f"Validation score: {val_scores[program_index]}")
    print(f"Saved to: {output_path}")
    print("=" * 60)
    
    return output_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Recover GEPA-optimized program into DSPy format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "--gepa-state",
        help="Path to gepa_state.bin file (default: auto-find latest)"
    )
    parser.add_argument(
        "--output",
        help="Output path for recovered program (default: auto-generate from timestamp)"
    )
    parser.add_argument(
        "--base-module",
        help="Base module to merge into (default: auto-detects latest compiled task_agent)"
    )
    parser.add_argument(
        "--program-index",
        type=int,
        help="Program index to recover (default: best scoring)"
    )
    
    args = parser.parse_args()
    
    # Find gepa state if not provided
    gepa_state_path = args.gepa_state
    if gepa_state_path is None:
        gepa_state_path = find_latest_gepa_state()
        if gepa_state_path is None:
            print("Error: No gepa_state.bin files found in /app/data/logs/gaia/optimize/")
            print("Please specify --gepa-state explicitly")
            exit(1)
        print(f"Auto-detected latest GEPA state: {gepa_state_path}\n")
    
    recover_gepa_program(
        gepa_state_path=gepa_state_path,
        output_path=args.output,
        base_module_path=args.base_module,
        program_index=args.program_index,
    )

