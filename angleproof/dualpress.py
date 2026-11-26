"""Compatibility alias for :mod:`angleproof.duopress`."""
from .duopress import *  # noqa: F403
from . import duopress as _implementation

plan_dual_press = _implementation.plan_geometry
dual_press_reading = _implementation.solve_reading
dual_probe = _implementation.probe_adopted
