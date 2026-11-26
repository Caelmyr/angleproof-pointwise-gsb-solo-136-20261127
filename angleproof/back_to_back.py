"""Compatibility alias for :mod:`angleproof.duopress`."""
from .duopress import *  # noqa: F403
from . import duopress as _implementation

create_back_to_back_proof = _implementation.solve_reading
back_to_back_probe = _implementation.probe_adopted
