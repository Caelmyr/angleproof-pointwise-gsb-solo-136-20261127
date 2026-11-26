"""Contrast and direction from repeated bar targets at known camera placements."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy import signal

from .coverage import detail_limit, stack_limit
from .geometry import aligned
from .imaging import InputError, LUMA, Rect, number, outline, quantiles
from .library import Original, Reading


@dataclass(frozen=True, slots=True)
class BarResponse:
    cycle: float
    phase: float
    strength: float
    coherence: float
    available: float
    usable_lines: int
    bar_luma: tuple[float, float]
    extrema: tuple[float, float]

    def record(self) -> dict:
        return {
            "bar_pair_pitch_px": round(self.cycle, 7),
            "frequency_cycles_per_px": round(1 / self.cycle, 8),
            "phase_cycles": round(self.phase, 7),
            "measured_contrast": round(self.strength, 7),
            "line_coherence": round(self.coherence, 7),
            "opaque_fraction": round(self.available, 7),
            "selected_lines": self.usable_lines,
            "observed_dark_light_bar_luma": list(self.bar_luma),
            "profile_min_max": list(self.extrema),
        }


@dataclass(frozen=True, slots=True)
class RowEvidence:
    original_index: int
    values: np.ndarray
    support: np.ndarray
    centered: np.ndarray
    weight: np.ndarray


def _rows(
    luma: np.ndarray, support: np.ndarray, axis: str, period: float,
) -> list[RowEvidence]:
    if axis not in {"horizontal", "vertical"}:
        raise InputError("Choose vertical or horizontal printed bars.")
    along, live = (luma, support) if axis == "vertical" else (luma.T, support.T)
    if along.shape[1] < period * 4 or along.shape[0] < 4:
        raise InputError("The bar field must span four bar pairs and at least four perpendicular rows.")
    taper = signal.windows.tukey(along.shape[1], .22)
    result = []
    step = max(1, int(np.ceil(along.shape[0] / 72)))
    for i in range(0, along.shape[0], step):
        valid = live[i]
        if valid.mean() < .7:
            continue
        measured = along[i]
        mid = np.sum(measured[valid] * taper[valid]) / max(1e-8, np.sum(taper[valid]))
        weight = taper * valid
        result.append(RowEvidence(i, measured, valid, (measured - mid) * weight, weight))
    if len(result) < 4:
        raise InputError("At least four lines need 70% opaque support in the bar target.")
    return result


def _bar_frequency(
    luma: np.ndarray, support: np.ndarray, axis: str, period: float, auto: float,
) -> tuple[BarResponse, list[dict], dict]:
    available = _rows(luma, support, axis, period)
    length = len(available[0].values)
    pixels = np.arange(length)
    values = np.stack([item.centered for item in available])
    weights = np.stack([item.weight for item in available])
    pitch_target = period
    rows = []
    if auto > 0:
        rates = np.linspace(max(2.1, period * (1 - auto)), period * (1 + auto), 141)
        factors = np.exp(-2j * pi * pixels[None, :] / rates[:, None])
        scores = np.median(np.abs(values @ factors.T), axis=0)
        best = int(np.argmax(scores))
        pitch_target = float(rates[best])
    phase = np.exp(-2j * pi * pixels / pitch_target)
    references = (values @ phase) / weights.sum(axis=1)
    angle = float((-np.angle(np.mean(references)) / (2 * pi)) % 1)
    amplitudes = np.abs(references)
    coherence = float(abs(references.mean()) / max(amplitudes.mean(), 1e-8))
    signal_fraction = ((pixels / pitch_target - angle + .5) % 1) - .5
    bright = np.abs(signal_fraction) < .15
    dark = np.abs(signal_fraction) > .35
    samples_hi: list[float] = []
    samples_lo: list[float] = []
    for item, response in zip(available, references, strict=True):
        white = item.values[item.support & bright]
        black = item.values[item.support & dark]
        a = round(float(np.median(white)), 6) if white.size else None
        b = round(float(np.median(black)), 6) if black.size else None
        if a is not None and b is not None:
            samples_hi.append(a)
            samples_lo.append(b)
        rows.append({
            "across_bar_index": item.original_index,
            "support": round(float(item.support.mean()), 6),
            "white_bar_luma": a, "dark_bar_luma": b,
            "amplitude": round(float(abs(response)), 8),
            "phase_cycles": round(float((-np.angle(response) / (2 * pi)) % 1), 7),
        })
    if len(samples_lo) < 4:
        raise InputError("The observed bar centers do not provide enough supported light and dark samples.")
    lo, hi = [float(np.median(sample)) for sample in (samples_lo, samples_hi)]
    contrast = (hi - lo) / max(hi + lo, 1e-7)
    valid = luma[support]
    response = BarResponse(
        pitch_target, angle, contrast, coherence, float(support.mean()), len(available),
        (round(lo, 7), round(hi, 7)), (round(float(valid.min()), 7), round(float(valid.max()), 7)),
    )
    sample = np.stack([row.values for row in available])
    selected = np.stack([row.support for row in available])
    pixel_support = selected.sum(axis=0)
    profile = np.where(selected, sample, 0).sum(axis=0) / np.maximum(1, pixel_support)
    chart = {
        "label": "Pixel position across the bars",
        "points": [
            {"x": i, "y": round(float(value), 6) if pixel_support[i] else None}
            for i, value in enumerate(profile)
        ],
    }
    return response, rows, chart


def _support(plane: Original, photo: Original, area: Rect) -> tuple[np.ndarray, np.ndarray]:
    rgb, valid = aligned(photo.frame, photo.placement, area)
    valid &= plane.frame.valid[area.slices]
    return rgb @ LUMA / 255, valid


def analyze(
    plane: Original, photo: Original, field: Rect, axis: str, nominal: float, scan: float,
) -> Reading:
    detail_limit(field, "printed bar target")
    luma, alpha = _support(plane, photo, field)
    analysis, rows, chart = _bar_frequency(luma, alpha, axis, nominal, scan)
    result = Reading("bars", "Printed bar contrast")
    result.include(plane, photo)
    result.fields = {
        "original": photo.name, "angle_deg": photo.angle, "bar_orientation": axis,
        "marked_pitch_px": nominal, "field": field.as_dict(), **analysis.record(), "chart": chart,
    }
    result.rows = rows
    result.marks = [outline(field, "Bar target")]
    result.scope = {"source_id": plane.id, "field": field.as_dict()}
    result.hints.append("Contrast compares bright and dark bar centers from a single periodic printed target.")
    return result


def sweep(
    plane: Original, photos: list[Original], area: Rect, orientation: str,
    nominal: float, scan: float, opts: dict,
) -> Reading:
    detail_limit(area, "bar target series")
    stack_limit(area, len(photos))
    minimum = number(opts.get("minimum_contrast", .12), "readable bar contrast", .005, .9)
    line_threshold = number(opts.get("line_coherence", .62), "minimum phase agreement", .1, .98)
    result = Reading("bars-sweep", "Printed bar readability by angle")
    result.include(plane, *photos)
    confirmed = []
    for photo in photos:
        details = {"original": photo.name, "source_id": photo.id, "angle_deg": photo.angle}
        luma, alpha = _support(plane, photo, area)
        try:
            response, _, _ = _bar_frequency(luma, alpha, orientation, nominal, scan)
        except InputError as error:
            result.rows.append({**details, "usable": False, "reason": str(error)})
            continue
        tested = response.coherence >= line_threshold
        readable = tested and response.strength >= minimum
        result.rows.append({
            **details, **response.record(), "usable": tested, "visible": readable,
        })
        if readable:
            confirmed.append(response.strength)
    result.fields = {
        "usable_stations": sum(row["usable"] for row in result.rows),
        "visible_stations": len(confirmed), "contrast_minimum": minimum,
        "contrast_when_visible": quantiles(np.array(confirmed)),
        "chart": {"points": [{"x": row["angle_deg"], "y": row.get("measured_contrast")} for row in result.rows]},
    }
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    result.marks = [outline(area, "Bar target")]
    return result
