"""Compatibility alias for researchpath.preparation.evidence_screening."""
import sys
from .preparation import evidence_screening as _implementation
sys.modules[__name__] = _implementation
