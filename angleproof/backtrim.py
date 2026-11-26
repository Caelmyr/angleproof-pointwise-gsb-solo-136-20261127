"""Compatibility alias for :mod:`angleproof.duopress`."""
from .duopress import *  # noqa: F403
from . import duopress as _implementation

plan_back_trim = _implementation.plan_geometry
back_trim_reading = _implementation.solve_reading
probe_back_trim = _implementation.probe_adopted
