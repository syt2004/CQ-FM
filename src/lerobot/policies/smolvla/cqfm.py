"""Compatibility bridge from LeRobot's SmolVLA policy to the CQ-FM research module.

The implementation lives under ``CQ-FM/src`` so that project-owned code stays
separate from upstream LeRobot code.  Keeping this bridge in the policy package
preserves existing imports and checkpoint loading.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_CORE_PATH = Path(__file__).resolve().parents[4] / "CQ-FM" / "src" / "cqfm_core.py"
_MODULE_NAME = "cqfm_research_core"

if not _CORE_PATH.is_file():
    raise ImportError(f"CQ-FM core module was not found at {_CORE_PATH}")

_SPEC = importlib.util.spec_from_file_location(_MODULE_NAME, _CORE_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load CQ-FM core module from {_CORE_PATH}")

_CORE = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault(_MODULE_NAME, _CORE)
_SPEC.loader.exec_module(_CORE)

MultiSuiteConsequenceNet = _CORE.MultiSuiteConsequenceNet
ConsequencePullbackMetric = _CORE.ConsequencePullbackMetric
consequence_pullback_loss = _CORE.consequence_pullback_loss

__all__ = [
    "ConsequencePullbackMetric",
    "MultiSuiteConsequenceNet",
    "consequence_pullback_loss",
]
