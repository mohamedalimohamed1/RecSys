"""Compatibility alias for researchpath.preparation.evidence_acquisition."""
import sys
from .preparation import evidence_acquisition as _implementation
sys.modules[__name__] = _implementation
