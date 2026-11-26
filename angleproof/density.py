"""Opaque patch and line readings on a defined original intensity grid."""

from __future__ import annotations

from math import atan2, degrees, hypot

import numpy as np
from scipy import ndimage

from .geometry import sample
from .imaging import (
    InputError, LUMA, Rect, describe_support, dot, gray_png, line_steps, outline, quantiles, segment, to_png,
)
from .library import Original, Reading


def _channel_data(origin: Original, name: str) -> np.ndarray:
    if name == "luma":
        return origin.frame.luminance()
    if name == "linear":
        return origin.frame.luminance(linear=True)
    keys = {"red": 0, "green": 1, "blue": 2}
    if name in keys:
        return origin.frame.rgb[:, :, keys[name]].astype(np.float32) / 255
    raise InputError("Choose RGB, display luma, or linear luminance.")


def histogram(source: Original, area: Rect, channel: str, bins: int) -> Reading:
    field = _channel_data(source, channel)[area.slices]
    opaque = source.frame.valid[area.slices]
    values = field[opaque]
    if values.size == 0:
        raise InputError("The marked field has no supported pixels.")
    counts, edges = np.histogram(values, range=(0, 1), bins=bins)
    ys, xs = np.where(opaque)
    med = np.median(values)
    witness = int(np.argmin(np.abs(values - med)))
    result = Reading("histogram", "Original intensity distribution")
    result.include(source)
    result.fields = {
        "field": area.as_dict(),
        "channel": channel,
        "supported": int(values.size),
        "mean": round(float(values.mean()), 6),
        "standard_deviation": round(float(values.std()), 6),
        "low10_median_high90": quantiles(values),
        "clipped_low_fraction": round(float((values <= 1 / 255).mean()), 6),
        "clipped_high_fraction": round(float((values >= 254 / 255).mean()), 6),
    }
    result.rows = [
        {"bin": i + 1, "lower": round(float(a), 6), "upper": round(float(b), 6), "pixels": int(n)}
        for i, (a, b, n) in enumerate(zip(edges[:-1], edges[1:], counts, strict=True))
    ]
    result.marks = [outline(area, "Histogram"), dot(area.x + int(xs[witness]), area.y + int(ys[witness]), "Median example")]
    result.scope = {"source_id": source.id, "field": area.as_dict()}
    return result


def _optical(value: np.ndarray, reference: float) -> np.ndarray:
    return np.log10(reference / np.maximum(value, 1 / 65535))


def optical_map(
    source: Original, area: Rect, white: Rect, channel: str,
) -> Reading:
    all_values = _channel_data(source, channel)
    valid = source.frame.valid
    white_values = all_values[white.slices][valid[white.slices]]
    if white_values.size < 8:
        raise InputError("The paper reference needs at least eight opaque pixels.")
    white_level = float(np.median(white_values))
    if white_level < .025:
        raise InputError("The marked press-white patch is too dark.")
    patch = all_values[area.slices]
    support = valid[area.slices]
    if not support.any():
        raise InputError("The marked field has no opaque pixels.")
    d = _optical(patch, white_level)
    clean = d[support]
    result = Reading("density", "Optical density against a white patch")
    result.include(source)
    result.fields = {
        "channel": channel, "field": area.as_dict(), "white_patch": white.as_dict(),
        "white_level": round(white_level, 7), "white_pixels": int(white_values.size),
        "observed_density": quantiles(clean, (0, .1, .5, .9, 1)),
        "zero_or_negative_density_px": int((clean <= 0).sum()),
        "supported": int(support.sum()),
    }
    result.rows = []
    for top, result_row in enumerate(np.linspace(0, area.h - 1, min(24, area.h)).astype(int)):
        valid_row = support[result_row]
        result.rows.append({
            "source_y": int(result_row + area.y),
            "opaque": int(valid_row.sum()),
            "density_p10_p50_p90": quantiles(d[result_row][valid_row]),
        })
    high = max(.2, float(np.quantile(clean, .95)))
    result.files["relative-density.png"] = gray_png(d, support, -.1, high)
    result.marks = [outline(area, "Trace field"), outline(white, "White patch", "orange")]
    result.scope = {"source_id": source.id, "field": area.as_dict()}
    result.hints.append("The density scale is relative to this marked paper patch and selected image channel.")
    return result


def line_profile(
    source: Original, start: tuple[float, float], end: tuple[float, float],
    half: int, scale: dict | None, channel: str,
) -> Reading:
    w, h = source.frame.size
    board = Rect(0, 0, w, h)
    if not board.contains(*start) or not board.contains(*end):
        raise InputError("Mark both line ends on the source image.")
    x, y, distance = line_steps(start, end)
    vx, vy = end[0] - start[0], end[1] - start[1]
    length = hypot(vx, vy)
    offsets = np.arange(-half, half + 1, dtype=float)
    offset_x = x[:, None] + offsets[None, :] * (-vy / length)
    offset_y = y[:, None] + offsets[None, :] * (vx / length)
    intensity = _channel_data(source, channel)
    values, allowed = sample(intensity, source.frame.valid, offset_x, offset_y)
    valid_per_step = allowed.sum(axis=1)
    sums = np.sum(np.where(allowed, values, 0), axis=1)
    means = np.divide(sums, valid_per_step, out=np.zeros_like(sums), where=valid_per_step > 0)
    supported = valid_per_step > 0
    line_values = means[supported]
    if line_values.size == 0:
        raise InputError("The profile has no opaque support.")
    scale_factor = scale["px_per_mm"] if scale is not None else None
    result = Reading("line", "Cross-field intensity profile")
    result.include(source)
    result.fields = {
        "channel": channel, "samples": int(len(x)), "supported": int(supported.sum()),
        "half_width_px": half, "length_px": round(length, 6),
        "length_mm": round(length / scale_factor, 6) if scale_factor else None,
        "direction_deg": round(degrees(atan2(vy, vx)), 5),
        "values_p10_p50_p90": quantiles(line_values),
    }
    result.rows = [
        {"source_x": round(float(px), 6), "source_y": round(float(py), 6),
         "offset_px": round(float(step), 6),
         "offset_mm": round(float(step / scale_factor), 6) if scale_factor else None,
         "support": int(n), "mean": round(float(value), 7) if n else None}
        for px, py, step, n, value in zip(x, y, distance, valid_per_step, means, strict=True)
    ]
    result.marks = [segment(start, end, "Reading line"), dot(*start, "0"), dot(*end, "End")]
    result.fields["chart"] = {
        "points": [{"x": row["offset_px"], "y": row["mean"]} for row in result.rows],
        "label": "Offset along line (px)",
    }
    result.scope = {"source_id": source.id, "start": list(start), "end": list(end)}
    return result


def _regions(width: int, height: int, num: int) -> list[Rect]:
    xs = np.linspace(0, width, num + 1).astype(int)
    ys = np.linspace(0, height, num + 1).astype(int)
    return [
        Rect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))
        for y1, y2 in zip(ys, ys[1:]) for x1, x2 in zip(xs, xs[1:])
    ]


def uniformity(source: Original, area: Rect, divisions: int, min_support: float) -> Reading:
    frame = source.frame.field(area)
    if min(frame.size) < divisions * 4:
        raise InputError("Mark a larger area for the selected grid.")
    luma = frame.luminance()
    support = frame.valid
    local_cells = _regions(frame.width, frame.height, divisions)
    result = Reading("uniformity", "Flat patch uniformity")
    result.include(source)
    result.marks = [outline(area, "Grid field")]
    valid_medians = []
    preview = np.zeros((area.h, area.w), dtype=np.float32)
    preview_support = np.zeros((area.h, area.w), dtype=bool)
    for index, cell in enumerate(local_cells, 1):
        present = support[cell.slices]
        clean = luma[cell.slices][present]
        good = len(clean) / cell.area >= min_support
        median = float(np.median(clean)) if good else None
        extent = quantiles(clean, (.05, .95))
        in_frame = Rect(area.x + cell.x, area.y + cell.y, cell.w, cell.h)
        if good:
            valid_medians.append(median)
            preview[cell.slices] = median
            preview_support[cell.slices] = present
        result.marks.append(outline(in_frame, str(index), "teal" if good else "orange"))
        result.rows.append({
            "cell": index, "field": in_frame.as_dict(), "fraction": round(len(clean) / cell.area, 6),
            "median_luma": round(median, 6) if good else None, "p05_p95": extent if good else [None, None],
        })
    if not valid_medians:
        raise InputError("No tile has enough opaque support.")
    low, high = min(valid_medians), max(valid_medians)
    result.fields = {
        "field": area.as_dict(), "grid": divisions, "supported_cells": len(valid_medians),
        "range_of_cell_medians": round(high - low, 6),
        "minimum_tile_coverage": min_support,
    }
    result.files["tile-uniformity.png"] = gray_png(preview, preview_support, low, max(low + .01, high))
    result.scope = {"source_id": source.id, "field": area.as_dict()}
    return result
