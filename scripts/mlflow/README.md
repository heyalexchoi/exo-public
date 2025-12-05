# MLflow Trace Export CLI

This directory contains utilities for working with MLflow traces.

## export_traces.py

A command-line interface (CLI) tool that exports MLflow traces by request ID to pretty-printed JSON files. Each exported trace includes both the trace's own tags and its associated run's tags.

### Usage

```bash
python scripts/mlflow/export_traces.py request_id1 request_id2 [...]
```

### Options

- `request_ids`: One or more request IDs of traces to export (required)
- `--tracking-uri TRACKING_URI`: MLflow tracking URI (optional, uses current config if not specified)
- `--output-dir OUTPUT_DIR`: Output directory for JSON files (default: `data/examples/requests`)
- `--force`: Force overwrite existing files (default: skip existing files with warning)
- `--verbose`, `-v`: Enable verbose output
- `--help`, `-h`: Show help message and exit

### Examples

```bash
# Export a single trace
python scripts/mlflow/export_traces.py abc123def456

# Export multiple traces
python scripts/mlflow/export_traces.py trace1 trace2 trace3

# Export with custom output directory
python scripts/mlflow/export_traces.py --output-dir /custom/path trace1

# Export with verbose output
python scripts/mlflow/export_traces.py --verbose trace1

# Force overwrite existing files
python scripts/mlflow/export_traces.py --force trace1 trace2

# Export from a specific MLflow tracking server
python scripts/mlflow/export_traces.py --tracking-uri http://localhost:5000 trace1
```

### File Handling Behavior

By default, the script will **skip** files that already exist and emit a warning. This prevents accidental overwrites of existing trace exports. To overwrite existing files, use the `--force` flag.

```bash
# First run - creates files
python scripts/mlflow/export_traces.py trace1 trace2
# Output: ✓ Exported trace trace1 to data/examples/requests/trace1.json
#         ✓ Exported trace trace2 to data/examples/requests/trace2.json

# Second run - skips existing files
python scripts/mlflow/export_traces.py trace1 trace2
# Output: ⚠ Warning: File data/examples/requests/trace1.json already exists, skipping. Use --force to overwrite.
#         ⚠ Warning: File data/examples/requests/trace2.json already exists, skipping. Use --force to overwrite.

# Force overwrite
python scripts/mlflow/export_traces.py --force trace1 trace2
# Output: ✓ Overwritten trace trace1 to data/examples/requests/trace1.json
#         ✓ Overwritten trace trace2 to data/examples/requests/trace2.json
```

### Output Format

The script generates pretty-printed JSON files named `{request_id}.json` in the specified output directory. Each file contains:

```json
{
  "experiment_id": "1",
  "execution_time_ms": 1500,
  "request": "{\"input\": \"example\"}",
  "request_id": "abc123def456",
  "request_metadata": {
    "run_id": "xyz789"
  },
  "response": "{\"output\": \"result\"}",
  "run_id": "xyz789",
  "run_tags": {
    "mlflow.runName": "example_run",
    "mlflow.user": "user"
  },
  "spans": [
    {
      "attributes": {},
      "end_time_ns": 1234567890123456789,
      "inputs": {...},
      "name": "example_span",
      "outputs": {...},
      "parent_id": null,
      "span_id": "span123",
      "span_type": "LLM",
      "start_time_ns": 1234567890123456700,
      "status": "OK"
    }
  ],
  "status": "OK",
  "timestamp_ms": 1234567890123,
  "trace_tags": {
    "example_tag": "example_value"
  }
}
```

### Key Features

- **Complete trace data**: Exports all trace information including spans, inputs, outputs, and metadata
- **Tag inclusion**: Includes both trace-level tags and associated run tags
- **Safe file handling**: Skips existing files by default, with optional force overwrite
- **Error handling**: Graceful handling of missing traces or run data
- **Progress tracking**: Visual progress indicator for batch operations
- **Rich output**: Color-coded console output with success/failure/skip indicators
- **Flexible configuration**: Supports custom tracking URIs and output directories

### Dependencies

The script requires the following Python packages:
- `mlflow`
- `rich` (for enhanced console output)
- Standard library modules: `argparse`, `json`, `pathlib`, `typing`

### Exit Codes

- `0`: Success (all traces exported successfully or skipped safely)
- `1`: Failure (one or more traces failed to export due to errors) 