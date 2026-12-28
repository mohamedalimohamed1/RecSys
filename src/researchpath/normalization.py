"""Compatibility alias for researchpath.preparation.normalization."""
import sys
from .preparation import normalization as _implementation
sys.modules[__name__] = _implementation
