#!/usr/bin/env python3
"""
MLflow Trace Export CLI

This script exports MLflow traces by request_id to pretty-printed JSON files.
Each exported trace includes both the trace's own tags and its associated run's tags.

Trace has `spans` attribute of which we are interested in the `span_type` == "LLM".
Within that, the `inputs` and `outputs` attributes provide the example.

Saves to examples/ dir by default.

Usage:
    # Export all traces with fix_for_training=true and notes present
    python scripts/mlflow/export_traces.py
    
    
    # Export specific traces by request ID
    python scripts/mlflow/export_traces.py --requests request_id1 request_id2 ...
    
    
    # With custom tracking URI
    python scripts/mlflow/export_traces.py --requests request_id1
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Set

import mlflow
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

# Set up rich console for better output
console = Console()


def setup_mlflow_client() -> MlflowClient:
    """
    Setup MLflow client.
    
    Returns:
        Configured MLflow client.
    """
    current_uri = mlflow.get_tracking_uri()
    console.print(f"[blue]Using current tracking URI: {current_uri}[/blue]")
    return MlflowClient()


def debug_trace_tags(client: MlflowClient, request_id: str) -> None:
    """
    Debug function to compare tags from different access methods.
    """
    console.print(f"[blue]=== Debug trace tags for {request_id} ===[/blue]")
    
    try:
        # Method 1: Get trace directly
        trace_direct = client.get_trace(request_id)
        direct_tags = getattr(trace_direct.info, 'tags', {}) or {}
        console.print(f"[blue]Direct get_trace tags: {direct_tags}[/blue]")
        
        # Check assessments field
        assessments = getattr(trace_direct.info, 'assessments', None)
        console.print(f"[blue]Assessments: {assessments}[/blue]")
        
        # Check request_metadata more thoroughly
        request_metadata = getattr(trace_direct.info, 'request_metadata', {}) or {}
        console.print(f"[blue]Request metadata: {request_metadata}[/blue]")
        
        # Check if there are tags in the data section
        if hasattr(trace_direct, 'data') and trace_direct.data:
            data_dict = trace_direct.data.to_dict() if hasattr(trace_direct.data, 'to_dict') else None
            if data_dict:
                console.print(f"[blue]Data dict keys: {list(data_dict.keys())}[/blue]")
                if 'tags' in data_dict:
                    console.print(f"[blue]Data tags: {data_dict['tags']}[/blue]")
        
        # Try to get the full trace as dict to see all available data
        trace_dict = trace_direct.to_dict() if hasattr(trace_direct, 'to_dict') else None
        if trace_dict:
            console.print(f"[blue]Full trace dict keys: {list(trace_dict.keys())}[/blue]")
            if 'info' in trace_dict and 'tags' in trace_dict['info']:
                console.print(f"[blue]Full trace dict tags: {trace_dict['info']['tags']}[/blue]")
        
    except Exception as e:
        console.print(f"[red]Error in debug_trace_tags: {e}[/red]")
        import traceback
        console.print(f"[red]Traceback: {traceback.format_exc()}[/red]")


def get_filtered_trace_ids(client: MlflowClient) -> tuple[List[str], List[str]]:
    """
    Get trace IDs that match the filtering criteria and warnings.
    
    Args:
        client: MLflow client instance.
        
    Returns:
        Tuple of (valid_request_ids, warning_request_ids).
        valid_request_ids: Request IDs with fix_for_training=true and notes present.
        warning_request_ids: Request IDs with fix_for_training=true but no notes.
    """
    try:
        # Get all experiments first
        experiments = client.search_experiments()
        experiment_ids = [str(exp.experiment_id) for exp in experiments if exp.experiment_id is not None]
        
        console.print(f"[blue]Found experiments: {experiment_ids}[/blue]")
        
        # Search for traces with fix_for_training=true using filter
        console.print("[blue]Searching for traces with fix_for_training=true...[/blue]")
        traces_with_fix_for_training = client.search_traces(
            experiment_ids=experiment_ids,
            filter_string="tags.fix_for_training = 'true'"
        )
        
        console.print(f"[blue]Found {len(traces_with_fix_for_training)} traces with fix_for_training=true[/blue]")
        
        valid_request_ids = []
        warning_request_ids = []
        
        for trace in traces_with_fix_for_training:
            request_id = trace.info.request_id
            trace_tags = getattr(trace.info, 'tags', {}) or {}
            
            console.print(f"[green]Trace {request_id} has fix_for_training=true[/green]")
            console.print(f"[blue]  Tags: {trace_tags}[/blue]")
            
            # Check if notes tag exists and has a value
            notes = trace_tags.get('notes')
            fixed = trace_tags.get('fixed') == 'true'
            if notes and notes.strip() and not fixed:
                valid_request_ids.append(request_id)
                console.print(f"[green]✓ Valid trace: {request_id} (has notes)[/green]")
            elif fixed:
                console.print(f"[green]✓ Valid trace: {request_id} (already fixed)[/green]")
            else:
                warning_request_ids.append(request_id)
                console.print(f"[yellow]⚠ Warning trace: {request_id} (no notes)[/yellow]")
        
        return valid_request_ids, warning_request_ids
        
    except Exception as e:
        console.print(f"[red]Error searching traces: {e}[/red]")
        import traceback
        console.print(f"[red]Full traceback: {traceback.format_exc()}[/red]")
        return [], []


def get_trace_data(client: MlflowClient, request_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieve trace data including trace tags and associated run tags.
    
    Args:
        client: MLflow client instance.
        request_id: The request ID of the trace to retrieve.
        
    Returns:
        Dictionary containing trace data with tags, or None if not found.
    """
    try:
        # Get the trace by request_id
        trace = client.get_trace(request_id)
        
        # Extract trace information with safer access
        try:
            trace_data = {
                "request_id": trace.info.request_id,
                "execution_time_ms": trace.info.execution_time_ms,
                "status": trace.info.status.name if hasattr(trace.info.status, 'name') else str(trace.info.status),
                "timestamp_ms": trace.info.timestamp_ms,
                "experiment_id": trace.info.experiment_id,
                "trace_tags": getattr(trace.info, 'tags', None) or {},
            }
        except AttributeError as e:
            console.print(f"[red]Error accessing trace info attributes: {e}[/red]")
            return None
        
        # Add request metadata if available
        try:
            if hasattr(trace.info, 'request_metadata') and trace.info.request_metadata:
                trace_data["request_metadata"] = trace.info.request_metadata
                
                # Check if there's a run_id in request_metadata
                run_id = trace.info.request_metadata.get('run_id')
                if run_id:
                    try:
                        run = client.get_run(run_id)
                        trace_data["run_id"] = run_id
                        trace_data["run_tags"] = getattr(run.data, 'tags', None) or {}
                    except MlflowException as e:
                        console.print(f"[yellow]Warning: Could not retrieve run {run_id} for trace {request_id}: {e}[/yellow]")
                        trace_data["run_tags"] = {}
                else:
                    trace_data["run_tags"] = {}
            else:
                trace_data["run_tags"] = {}
        except Exception as e:
            console.print(f"[red]Error processing request metadata: {e}[/red]")
            trace_data["run_tags"] = {}
        
        # Add filtered trace data (spans only, no request/response)
        if trace.data:
            # Filter spans to only include LLM type spans
            if hasattr(trace.data, 'spans') and trace.data.spans:
                llm_spans = []
                for span in trace.data.spans:
                    # Only include LLM type spans
                    span_type = getattr(span, 'span_type', 'UNKNOWN')
                    if span_type == "LLM":
                        # Filter out redundant MLflow keys from attributes
                        attributes = getattr(span, 'attributes', None) or {}
                        filtered_attributes = {
                            k: v for k, v in attributes.items() 
                            if k not in ["mlflow.spanInputs", "mlflow.spanOutputs"]
                        }
                        
                        span_dict = {
                            "span_id": span.span_id,
                            "parent_id": span.parent_id,
                            "name": span.name,
                            "start_time_ns": span.start_time_ns,
                            "end_time_ns": span.end_time_ns,
                            "status": span.status.status_code.value if hasattr(span.status, 'status_code') else str(span.status),
                            "span_type": span_type,
                            "attributes": filtered_attributes,
                            "inputs": span.inputs,
                            "outputs": span.outputs,
                        }
                        # Add events if any
                        if hasattr(span, 'events') and span.events:
                            span_dict["events"] = [
                                {
                                    "name": event.name,
                                    "timestamp": event.timestamp,
                                    "attributes": getattr(event, 'attributes', None) or {}
                                }
                                for event in span.events
                            ]
                        llm_spans.append(span_dict)
                
                # Only add spans if there are LLM spans
                if llm_spans:
                    trace_data["spans"] = llm_spans
            
        return trace_data
        
    except MlflowException as e:
        console.print(f"[red]Error retrieving trace {request_id}: {e}[/red]")
        return None
    except Exception as e:
        console.print(f"[red]Unexpected error retrieving trace {request_id}: {e}[/red]")
        return None


def export_trace_to_json(trace_data: Dict[str, Any], base_output_dir: Path, force: bool = False) -> bool:
    """
    Export trace data to a pretty-printed JSON file.
    
    Args:
        trace_data: Dictionary containing trace data.
        base_output_dir: Base directory where to save the JSON file.
        force: If True, overwrite existing files. If False, skip existing files.
        
    Returns:
        True if successful, False otherwise.
    """
    try:
        request_id = trace_data["request_id"]
        trace_tags = trace_data.get("trace_tags", {})
        
        # Get module_type from trace_tags, default to 'unknown' if not present
        module_type = trace_tags.get("module_type", "unknown")
        
        # Create output directory structure: base_output_dir/module_type/
        output_dir = base_output_dir / module_type
        output_file = output_dir / f"{request_id}.json"
        
        # Ensure output directory exists
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Check if file already exists
        file_existed = output_file.exists()
        if file_existed and not force:
            console.print(f"[yellow]⚠ Warning: File {output_file} already exists, skipping. Use --force to overwrite.[/yellow]")
            return False
        
        # Write pretty-printed JSON
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(trace_data, f, indent=2, ensure_ascii=False, sort_keys=True)
        
        action = "Overwritten" if file_existed and force else "Exported"
        console.print(f"[green]✓ {action} trace {request_id} (module_type: {module_type}) to {output_file}[/green]")
        return True
        
    except Exception as e:
        console.print(f"[red]Error exporting trace {trace_data.get('request_id', 'unknown')}: {e}[/red]")
        return False


def main() -> int:
    """
    Main CLI function.
    
    Returns:
        Exit code (0 for success, 1 for failure).
    """
    parser = argparse.ArgumentParser(
        description="Export MLflow traces to pretty-printed JSON files",
        epilog="Example: python scripts/mlflow/export_traces.py --requests abc123 def456"
    )
    
    parser.add_argument(
        "--requests",
        nargs="+",
        help="One or more request IDs of traces to export (if not provided, filters all traces)"
    )
    
    parser.add_argument(
        "--debug-request-id",
        type=str,
        help="Debug a specific request ID to see all available trace data"
    )
    
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("examples/requests"),
        help="Base output directory for JSON files (default: examples/requests)"
    )
    
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force overwrite existing files"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    # Setup MLflow client
    try:
        client = setup_mlflow_client()
    except Exception as e:
        console.print(f"[red]Failed to setup MLflow client: {e}[/red]")
        return 1
    
    # Debug mode - just examine one specific trace
    if args.debug_request_id:
        console.print(f"[blue]Debug mode for request ID: {args.debug_request_id}[/blue]")
        debug_trace_tags(client, args.debug_request_id)
        return 0
    
    # Determine which request IDs to process
    request_ids = []
    if args.requests:
        # Use provided request IDs
        request_ids = args.requests
        console.print(f"[blue]Processing {len(request_ids)} specified request IDs[/blue]")
    else:
        # Filter traces by tags
        console.print("[blue]Filtering traces by fix_for_training=true and notes present...[/blue]")
        valid_request_ids, warning_request_ids = get_filtered_trace_ids(client)
        
        # Show warnings for traces with fix_for_training=true but no notes
        if warning_request_ids:
            console.print(f"[yellow]⚠ Warning: Found {len(warning_request_ids)} traces with fix_for_training=true but no notes:[/yellow]")
            for warning_id in warning_request_ids:
                console.print(f"[yellow]  - {warning_id}[/yellow]")
        
        request_ids = valid_request_ids
        console.print(f"[blue]Found {len(request_ids)} traces matching criteria[/blue]")
        
        if not request_ids:
            console.print("[yellow]No traces found matching the filtering criteria.[/yellow]")
            return 0
    
    # Process each request ID
    success_count = 0
    failed_count = 0
    skipped_count = 0
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True
    ) as progress:
        
        task = progress.add_task("Processing traces...", total=len(request_ids))
        
        for request_id in request_ids:
            progress.update(task, description=f"Processing {request_id}...")
            
            if args.verbose:
                console.print(f"[blue]Processing request ID: {request_id}[/blue]")
            
            # Get trace data
            trace_data = get_trace_data(client, request_id)
            
            if trace_data is None:
                failed_count += 1
                progress.advance(task)
                continue
            
            # Export to JSON
            export_result = export_trace_to_json(trace_data, args.output_dir, args.force)
            if export_result:
                success_count += 1
            else:
                # Check if it was skipped due to existing file
                trace_tags = trace_data.get("trace_tags", {})
                module_type = trace_tags.get("module_type", "unknown")
                output_file = args.output_dir / module_type / f"{request_id}.json"
                if output_file.exists() and not args.force:
                    skipped_count += 1
                else:
                    failed_count += 1
            
            progress.advance(task)
    
    # Print summary
    console.print("\n[bold]Summary:[/bold]")
    console.print(f"[green]Successfully exported: {success_count}[/green]")
    if skipped_count > 0:
        console.print(f"[yellow]Skipped (already exist): {skipped_count}[/yellow]")
    console.print(f"[red]Failed to export: {failed_count}[/red]")
    console.print(f"[blue]Output directory: {args.output_dir.absolute()}[/blue]")
    
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
