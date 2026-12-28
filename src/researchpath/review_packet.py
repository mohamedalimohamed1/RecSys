"""Compatibility alias for researchpath.preparation.review_packet."""
import sys
from .preparation import review_packet as _implementation
sys.modules[__name__] = _implementation
