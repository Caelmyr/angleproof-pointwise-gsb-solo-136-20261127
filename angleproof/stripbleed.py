"""Compatibility alias for the adopted strip-bleed workflow."""

from .bandbleed import *  # noqa: F401,F403
from .bandbleed import calibrate_reading, probe_reading

calibrate = calibrate_reading
review = probe_reading
