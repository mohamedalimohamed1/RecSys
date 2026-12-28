"""Compatibility alias for researchpath.preparation.final_dataset."""
import sys
from .preparation import final_dataset as _implementation
sys.modules[__name__] = _implementation
