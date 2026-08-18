"""Load modules from CQ-FM/src without turning the hyphenated project into a package."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"


def load_research_module(name: str):
    module_name = f"cqfm_research_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = SOURCE_ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
