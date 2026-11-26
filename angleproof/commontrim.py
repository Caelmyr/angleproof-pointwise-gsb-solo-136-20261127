"""Compatibility alias for the shared back-to-back trim planner."""
from .duopress import *  # noqa: F403
from . import duopress as _implementation

solve_common_trim = _implementation.solve_reading
plan_common_trim = _implementation.plan_geometry
back_to_back_proof = _implementation.solve_reading
dual_trim_proof = _implementation.solve_reading
common_trim_probe = _implementation.probe_adopted
