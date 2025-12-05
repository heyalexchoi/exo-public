"""
Script to process JSONL trace files and group by predictor name.

Reads a JSONL file containing trace records with trace_id, timestamp,
predictor_name, feedback, and estimated_impact. Groups records by the base
predictor name (first component when split by period) and writes each group
to a separate JSONL file organized by date.

python -m scripts.distill_gepa_instructions.write_predictor_feedback_files /app/data/full_trace_reflection_traces/full_trace_reflection_traces_20251112_153830.jsonl
"""

import argparse
import json
import logging
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def extract_predictor_base_name(predictor_name: str) -> str:
    """Extract the base predictor name by taking the first component.
    
    Args:
        predictor_name: Full predictor name like "browser_use_action_module.predict.module"
        
    Returns:
        Base predictor name like "browser_use_action_module"
        
    Example:
        >>> extract_predictor_base_name("browser_use_action_module.predict.module.predict")
        'browser_use_action_module'
    """
    return predictor_name.split('.')[0]


def read_jsonl(file_path: Path) -> List[Dict[str, Any]]:
    """Read JSONL file and return list of records.
    
    Args:
        file_path: Path to the JSONL file
        
    Returns:
        List of JSON objects from the file
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        json.JSONDecodeError: If a line contains invalid JSON
    """
    records = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise json.JSONDecodeError(
                    f"Invalid JSON on line {line_num}: {e.msg}",
                    e.doc,
                    e.pos
                )
    return records


def group_by_predictor(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group records by base predictor name.
    
    Args:
        records: List of trace records
        
    Returns:
        Dictionary mapping base predictor name to list of records
    """
    grouped = defaultdict(list)
    for record in records:
        predictor_name = record.get('predictor_name', '')
        base_name = extract_predictor_base_name(predictor_name)
        grouped[base_name].append(record)
    return dict(grouped)


def write_jsonl(file_path: Path, records: List[Dict[str, Any]]) -> None:
    """Write records to a JSONL file.
    
    Args:
        file_path: Path where the JSONL file should be written
        records: List of records to write
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        for record in records:
            json.dump(record, f, ensure_ascii=False)
            f.write('\n')


def main() -> None:
    """Process JSONL traces and group by predictor name."""
    parser = argparse.ArgumentParser(
        description='Process JSONL traces and group by predictor name'
    )
    parser.add_argument(
        'input_file',
        type=Path,
        help='Path to input JSONL file'
    )
    parser.add_argument(
        '--output-base-dir',
        type=Path,
        default=Path('/app/data/full_trace_reflection_traces'),
        help='Base output directory (default: /app/data/full_trace_reflection_traces)'
    )
    
    args = parser.parse_args()
    
    # Capture date at start of script run
    date_str = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    
    # Read input file
    logger.info(f"Reading {args.input_file}...")
    if not args.input_file.exists():
        logger.error(f"Input file not found: {args.input_file}")
        return
    
    records = read_jsonl(args.input_file)
    logger.info(f"Read {len(records)} records")
    
    if len(records) == 0:
        logger.warning("No records found in input file. Exiting.")
        return
    
    # Group by predictor name
    logger.info("Grouping by predictor name...")
    grouped = group_by_predictor(records)
    logger.info(f"Found {len(grouped)} unique predictor base names")
    
    # Write each group to a separate file
    output_dir = args.output_base_dir / date_str
    logger.info(f"Writing grouped files to {output_dir}...")
    
    for predictor_name, predictor_records in sorted(grouped.items()):
        output_file = output_dir / f"{predictor_name}.jsonl"
        write_jsonl(output_file, predictor_records)
        logger.info(f"  {predictor_name}: {len(predictor_records)} records -> {output_file}")
    
    logger.info("Done!")
    logger.info(f"Output directory: {output_dir.absolute()}")


if __name__ == '__main__':
    main()

