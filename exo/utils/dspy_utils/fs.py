from pathlib import Path

# exo/utils/dspy_utils/
current_dir = Path(__file__).parent

root_dir = current_dir.parent.parent.parent

data_dir = root_dir / "data"

COMPILED_MODULES_DIR = data_dir / "compiled_dspy_modules"

