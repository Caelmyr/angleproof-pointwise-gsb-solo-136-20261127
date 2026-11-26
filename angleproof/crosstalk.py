"""Compatibility name for ribbon/crosstalk bleed calibration."""

from .bandbleed import *  # noqa: F401,F403
from .bandbleed import calibrate_reading, probe_reading

calibrate = calibrate_reading
probe = probe_reading
