"""Vocabulary alias for bleed/leak calibration."""

from .bandbleed import *  # noqa: F401,F403
from .bandbleed import calibrate_reading, probe_reading

calibrate = calibrate_reading
fit = calibrate_reading
probe = probe_reading
review = probe_reading
