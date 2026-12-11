import ast
from pathlib import Path


def test_pipeline_module_has_valid_python_syntax():
    pipeline_path = Path(__file__).resolve().parents[1] / "src" / "gpu_market_pipeline.py"
    source = pipeline_path.read_text()
    ast.parse(source)
