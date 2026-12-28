"""Compatibility alias for researchpath.preparation.catalogue_expansion."""
import sys
from .preparation import catalogue_expansion as _implementation
sys.modules[__name__] = _implementation
