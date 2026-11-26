"""Periodic scan diagnostics for straight or regularly slanted lens ribs."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan, degrees, pi

import numpy as np
from scipy import ndimage, optimize, signal

from .imaging import Frame, InputError, Rect, number, outline, quantiles, segment
from .library import Original, Reading

MAX_PERIOD_WIDTH = 3600
_MIN_PERIODS = 5


@dataclass(frozen=True, slots=True)
class Lens:
    pitch: float
    offset: float
    slope: float

    @classmethod
    def read(cls, payload: object) -> Lens:
        if not isinstance(payload, dict):
            raise InputError("Set the lens pitch and phase or adopt a pitch reading first.")
        return cls(
            number(payload.get("pitch"), "lens pitch in pixels", 2.1, 150),
            number(payload.get("offset", 0), "first ridge offset in pixels", -4_000, 4_000),
            number(payload.get("slope", 0), "lens drift per row", -1.2, 1.2),
        )

    def as_dict(self) -> dict:
        return {"pitch": self.pitch, "offset": self.offset, "slope": self.slope}

    def coordinate(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        return (np.asarray(x) - self.offset - self.slope * np.asarray(y)) / self.pitch

    def column(self, lens_index: np.ndarray | float, row: np.ndarray | float, phase: float = 0) -> np.ndarray:
        return self.offset + self.slope * np.asarray(row) + (np.asarray(lens_index) + phase) * self.pitch

    def phase(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        value = self.coordinate(x, y)
        return value - np.floor(value)

    def marks(self, area: Rect, limit: int = 48) -> list[dict]:
        top = self.coordinate(area.x, area.y)
        right = self.coordinate(area.right - 1, area.y)
        lower = self.coordinate(area.x, area.bottom - 1)
        lower_right = self.coordinate(area.right - 1, area.bottom - 1)
        lo, hi = int(np.floor(min(top, lower))), int(np.ceil(max(right, lower_right)))
        step = max((hi - lo + limit - 1) // limit, 1)
        marks = []
        for idx in range(lo, hi + 1, step):
            x_top = float(self.column(idx, area.y))
            x_bottom = float(self.column(idx, area.bottom - 1))
            lo_y, hi_y = area.y, area.bottom - 1
            if abs(self.slope) < 1e-7 and not area.x <= x_top < area.right:
                continue
            if abs(self.slope) >= 1e-7:
                left = (area.x - self.offset - idx * self.pitch) / self.slope
                right = (area.right - 1 - self.offset - idx * self.pitch) / self.slope
                lo_y, hi_y = max(lo_y, min(left, right)), min(hi_y, max(left, right))
                if hi_y <= lo_y:
                    continue
                x_top, x_bottom = float(self.column(idx, lo_y)), float(self.column(idx, hi_y))
            marks.append(segment((x_top, lo_y), (x_bottom, hi_y), "", "teal"))
        return marks


@dataclass(frozen=True, slots=True)
class Band:
    y: int
    x: np.ndarray
    luma: np.ndarray
    weighted: np.ndarray
    strength: float
    support_fraction: float


def period_bands(frame: Frame, area: Rect, max_pitch: float) -> list[Band]:
    patch = frame.field(area)
    luminance = patch.luminance()
    support = patch.valid
    x = np.arange(area.x, area.right, dtype=np.float64)
    sample_rows = np.linspace(0, area.h - 1, min(area.h, 33)).round().astype(int)
    width = patch.width
    window = signal.windows.tukey(width, alpha=0.28)
    output = []
    for row in np.unique(sample_rows):
        mask = support[row]
        if mask.sum() < max(width * 0.45, _MIN_PERIODS * max_pitch):
            continue
        observed = luminance[row].astype(np.float64)
        smooth_values = ndimage.gaussian_filter1d(np.where(mask, observed, 0), max(3.0, max_pitch))
        smooth_weights = ndimage.gaussian_filter1d(mask.astype(float), max(3.0, max_pitch))
        drift = smooth_values / np.maximum(smooth_weights, 1e-7)
        centered = np.where(mask, observed - drift, 0)
        strength = np.sqrt(np.sum(centered**2) / mask.sum())
        if strength < 0.004:
            continue
        weights = window * mask
        output.append(Band(
            area.y + int(row), x, centered, weights / max(weights.sum(), 1), float(strength),
            float(mask.mean()),
        ))
    return output


def _peak_candidates(bands: list[Band], low_pitch: float, high_pitch: float) -> list[tuple[float, float]]:
    width = bands[0].x.size
    padded = 1 << int(np.ceil(np.log2(width * 8)))
    freqs = np.fft.rfftfreq(padded)
    allowed = (freqs >= 1 / high_pitch) & (freqs <= 1 / low_pitch)
    if not allowed.any():
        raise InputError("Use a wider field or a broader pitch bracket.")
    spectra = np.stack([
        np.abs(np.fft.rfft(band.luma * band.weighted, n=padded)) / band.strength
        for band in bands
    ])
    spectrum = np.median(spectra, axis=0)
    allowed_indices = np.where(allowed)[0]
    peaks, props = signal.find_peaks(spectrum, prominence=0.003)
    candidates = [index for index in peaks if allowed[index]]
    strongest = int(allowed_indices[np.argmax(spectrum[allowed])])
    if strongest not in candidates:
        candidates.append(strongest)
    candidates.sort(key=lambda i: float(spectrum[i]), reverse=True)
    rows = []
    for index in candidates[:8]:
        low_f = max(1 / high_pitch, (index - 1) / padded)
        high_f = min(1 / low_pitch, (index + 1) / padded)
        if high_f <= low_f:
            rows.append((1 / freqs[index], float(spectrum[index])))
            continue
        def cost(frequency: float) -> float:
            return -float(np.median(_amplitude(bands, frequency)))
        opt = optimize.minimize_scalar(cost, bounds=(low_f, high_f), method="bounded",
                                       options={"xatol": 1e-10})
        rows.append((1 / opt.x, max(0., -float(opt.fun))))
    return sorted(rows, key=lambda item: item[1], reverse=True)


def _complex(bands: list[Band], freq: float) -> np.ndarray:
    return np.array([
        np.dot(band.luma * band.weighted, np.exp(-2j * pi * freq * band.x)) / band.strength
        for band in bands
    ])


def _amplitude(bands: list[Band], freq: float) -> np.ndarray:
    return np.abs(_complex(bands, freq))


def _slope_scores(y: np.ndarray, frequency: float, c: np.ndarray, bound: float) -> tuple[float, float]:
    # A global slope rotates the row coefficients into one common phase.
    if bound == 0:
        return 0., float(abs(c.mean()))
    test_count = min(1601, max(121, int(10 * frequency * np.ptp(y) * bound) + 1))
    slopes = np.linspace(-bound, bound, test_count)
    centered = y - np.median(y)
    mean_phase = np.exp(2j * pi * frequency * slopes[:, None] * centered[None, :]) @ c
    peak = int(np.argmax(np.abs(mean_phase)))
    if peak == 0 or peak == test_count - 1:
        return float(slopes[peak]), float(abs(mean_phase[peak]) / len(c))
    def cost(slope: float) -> float:
        return -float(abs(np.mean(np.exp(2j * pi * frequency * slope * centered) * c)))
    fit = optimize.minimize_scalar(cost, method="bounded", bounds=(slopes[peak - 1], slopes[peak + 1]))
    return float(fit.x), -float(fit.fun)


def _describe_bands(
    bands: list[Band], samples: np.ndarray, lens: Lens,
) -> tuple[list[dict], list[float | None]]:
    rows = []
    errors = []
    for band, coefficient in zip(bands, samples, strict=True):
        phase = -float(np.angle(coefficient)) / (2 * pi)
        observed = phase * lens.pitch
        predicted = lens.offset + lens.slope * band.y
        signed_error = (observed - predicted + lens.pitch / 2) % lens.pitch - lens.pitch / 2
        errors.append(abs(signed_error))
        rows.append({
            "y": band.y, "ridge_first_px_mod_pitch": round(observed % lens.pitch, 5),
            "phase_residual_px": round(signed_error, 5), "response": round(float(abs(coefficient)), 5),
            "support": round(band.support_fraction, 5),
        })
    return rows, quantiles(np.array(errors), (.5, .9, 1))


def analyze(
    source: Original, area: Rect, low: float, high: float, slope_limit: float,
    scale: dict | None,
) -> Reading:
    if high <= low:
        raise InputError("The largest pitch must exceed the smallest pitch.")
    if area.w < _MIN_PERIODS * high or area.w > MAX_PERIOD_WIDTH:
        raise InputError("The field width should show at least five pitches and be at most 3,600 px.")
    bands = period_bands(source.frame, area, high)
    if len(bands) < 5:
        raise InputError("The scan needs five supported horizontal readings with visible rib contrast.")
    peaks = _peak_candidates(bands, low, high)
    pitch, peak_response = peaks[0]
    if peak_response < 0.06:
        raise InputError("No reliable repeating rib response was found in the requested pitch bracket.")
    y = np.array([band.y for band in bands], dtype=float)
    y0 = float(np.median(y))
    samples = _complex(bands, 1 / pitch)
    slope, coherence = _slope_scores(y, 1 / pitch, samples, slope_limit)
    centered = np.mean(samples * np.exp(2j * pi / pitch * slope * (y - y0)))
    phase_origin = (-np.angle(centered) * pitch / (2 * pi) - slope * y0) % pitch
    lens = Lens(round(pitch, 7), round(phase_origin, 7), round(slope, 8))
    summary, errors = _describe_bands(bands, samples, lens)
    result = Reading("pitch", "Lens pitch and slant")
    result.include(source)
    result.fields = {
        "lens_model": lens.as_dict(), "supported_rows": len(bands),
        "candidate_pitches": [{"pitch_px": round(p, 5), "response": round(r, 6)} for p, r in peaks],
        "relative_coherence": round(coherence / max(float(np.abs(samples).mean()), 1e-8), 7),
        "median_p90_max_phase_residual_px": errors,
        "degrees_from_vertical": round(degrees(atan(slope)), 4),
        "lenses_per_inch": round(25.4 * scale["px_per_mm"] / pitch, 5) if scale else None,
        "field": area.as_dict(),
    }
    result.rows = summary
    result.marks = [outline(area, "Pitch field"), *lens.marks(area)]
    result.scope = {"source_id": source.id, "field": area.as_dict()}
    result.hints.append("The phase fit assumes one uniform straight rib family across the marked field.")
    result.state = {"source_settings": {
        "source_id": source.id, "changes": {"lens": {**lens.as_dict(), "source_id": source.id}},
    }}
    return result


def phase_probe(lens: Lens, point_x: float, point_y: float, views: int) -> dict:
    lens_index = float(lens.coordinate(point_x, point_y))
    phase = lens_index % 1
    ridge = int(np.rint(lens_index))
    return {
        "lens_floor": int(np.floor(lens_index)),
        "lens_nearest_ridge": ridge,
        "phase": round(phase, 6),
        "distance_to_ridge_px": round((lens_index - ridge) * lens.pitch, 6),
        "view_slot": min(int(phase * views), views - 1) + 1,
        "view_count": views,
    }
