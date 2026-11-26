"""Cut edge and measured inspection strips for an image field."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np
from scipy import ndimage, signal

from .geometry import physical_distance, sample
from .imaging import InputError, LUMA, Rect, dot, gray_png, line_steps, outline, quantiles, rgba_values, segment, to_png
from .library import Original, Reading


@dataclass(frozen=True, slots=True)
class Strip:
    rgb: np.ndarray
    valid: np.ndarray
    distance: np.ndarray
    offsets: np.ndarray
    coords: tuple[np.ndarray, np.ndarray]

    @property
    def center(self) -> int:
        return len(self.offsets) // 2


def _strip(
    source: Original, a: tuple[float, float], b: tuple[float, float],
    half: int, samples: int,
) -> Strip:
    frame = source.frame
    full = Rect(0, 0, frame.width, frame.height)
    if not full.contains(*a) or not full.contains(*b):
        raise InputError("Place both center marks on the original.")
    xs, ys, distance = line_steps(a, b, samples)
    dx, dy = b[0] - a[0], b[1] - a[1]
    span = hypot(dx, dy)
    offsets = np.arange(-half, half + 1)
    x = xs[:, None] - offsets[None, :] * (dy / span)
    y = ys[:, None] + offsets[None, :] * (dx / span)
    rgb, valid = sample(frame.rgb, frame.valid, x, y)
    if not valid.any():
        raise InputError("No pixels of this strip are supported in the original.")
    return Strip(rgb, valid, distance, offsets, (x, y))


def _sample_marks(strip: Strip) -> list[dict]:
    x, y = strip.coords
    return [
        segment((float(x[i, 0]), float(y[i, 0])), (float(x[i, -1]), float(y[i, -1])), "", "teal")
        for i in np.linspace(0, len(strip.distance) - 1, min(11, len(strip.distance))).astype(int)
    ]


def strip_image(
    source: Original, first: tuple[float, float], last: tuple[float, float],
    half: int, maximum: int, scale: dict | None,
) -> Reading:
    line = _strip(source, first, last, half, maximum)
    sample_shape = line.valid.shape
    intensity = line.rgb @ LUMA / 255
    result = Reading("strip", "Straightened ribbon from the original")
    result.include(source)
    result.fields = {
        **physical_distance(first, last, scale),
        "output_shape": list(sample_shape), "max_transverse_px": int(half),
        "opaque_fraction": round(float(line.valid.mean()), 6),
        "original_start": list(first), "original_end": list(last),
    }
    for idx, width in enumerate(line.offsets):
        data = intensity[:, idx]
        valid = line.valid[:, idx]
        left_x, left_y = line.coords[0][0, idx], line.coords[1][0, idx]
        right_x, right_y = line.coords[0][-1, idx], line.coords[1][-1, idx]
        result.rows.append({
            "transverse_offset": int(width), "native_start": [round(float(left_x), 4), round(float(left_y), 4)],
            "native_end": [round(float(right_x), 4), round(float(right_y), 4)], "opaque_count": int(valid.sum()),
            "luma_p10_p50_p90": quantiles(data[valid]),
        })
    result.marks = [segment(first, last, "Ribbon axis"), *_sample_marks(line)]
    result.files["straightened-strip.png"] = to_png(
        rgba_values(line.rgb.transpose((1, 0, 2)), line.valid.T),
    )
    result.scope = {"source_id": source.id, "start": list(first), "end": list(last)}
    return result


def cut_edge(
    source: Original, first: tuple[float, float], last: tuple[float, float], half: int,
    threshold: float, prominence: float, ruler: dict | None,
) -> Reading:
    line = _strip(source, first, last, half, 1800)
    luma = line.rgb @ LUMA / 255
    window = np.logical_and(line.valid[:, :-2], line.valid[:, 2:])
    window &= line.valid[:, 1:-1]
    gradient = (luma[:, 2:] - luma[:, :-2]) / 2
    abs_gradient = np.where(window, np.abs(gradient), 0)
    index = np.argmax(abs_gradient, axis=1)
    row = np.arange(len(index))
    peak = abs_gradient[row, index]
    noise = np.median(abs_gradient, axis=1)
    support = (peak >= threshold) & (peak - noise >= prominence)
    if int(support.sum()) < 4:
        raise InputError("Crop around a stronger continuous print or cut edge.")
    transverse = line.offsets[index + 1]
    x, y = line.coords
    sources = np.column_stack((x[row, index + 1], y[row, index + 1]))
    distances = line.distance[support]
    slope, intercept = np.polyfit(distances, transverse[support], 1)
    fit = slope * line.distance + intercept
    residual = transverse - fit
    result = Reading("cut-edge", "Image edge drift along a marked cut")
    result.include(source)
    result.fields = {
        **physical_distance(first, last, ruler),
        "offset_p10_p50_p90": quantiles(transverse[support]),
        "residual_p10_p50_p90": quantiles(residual[support]),
        "offset_slope": round(float(slope), 7), "offset_at_first": round(float(intercept), 7),
        "samples": len(peak), "supported_edge_samples": int(support.sum()),
    }
    result.rows = [
        {"offset_along_px": round(float(here), 6), "transverse_px": int(off) if good else None,
         "source_x": round(float(xy[0]), 6) if good else None,
         "source_y": round(float(xy[1]), 6) if good else None,
         "fitted_offset_px": round(float(expect), 6), "gradient": round(float(strength), 6) if good else None}
        for here, off, good, xy, expect, strength in zip(
            line.distance, transverse, support, sources, fit, peak, strict=True,
        )
    ]
    result.fields["chart"] = {
        "points": [{"x": item["offset_along_px"], "y": item["transverse_px"]} for item in result.rows],
        "label": "Position along reference cut (px)",
    }
    together = np.flatnonzero(support)
    chosen = together[np.linspace(0, len(together) - 1, min(48, len(together))).astype(int)]
    result.marks = [segment(first, last, "Cut axis"), *[dot(*sources[i], "", "orange") for i in chosen]]
    result.files["cut-gradient-strip.png"] = gray_png(abs_gradient.T, window.T, 0, max(.08, float(peak.max())))
    result.scope = {"source_id": source.id, "start": list(first), "end": list(last)}
    result.hints.append("Pick one visible cut edge. An unrelated stronger edge in the marked ribbon can replace it.")
    return result
