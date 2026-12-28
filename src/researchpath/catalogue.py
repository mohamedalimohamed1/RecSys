"""Compatibility alias for researchpath.preparation.catalogue."""
import sys
from .preparation import catalogue as _implementation
sys.modules[__name__] = _implementation
