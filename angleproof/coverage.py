"""Supported footprints, overlap and aligned reference-plane differences."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .geometry import aligned, coverage_bounds, corner_trace, grids
from .imaging import InputError, Rect, describe_support, outline, quantiles, rgba_values, to_png
from .library import Original, Reading

MAX_STACK_PIXELS = 7_200_000
MAX_DETAIL_PIXELS = 1_600_000


def stack_limit(area: Rect, count: int) -> None:
    if count * area.area > MAX_STACK_PIXELS:
        raise InputError("Reduce the field or select fewer photographs for this stacked reading.")


def detail_limit(area: Rect, name: str) -> None:
    if area.area > MAX_DETAIL_PIXELS:
        raise InputError(f"Mark a smaller field for {name}. The limit is 1.6 million pixels.")


def absolute_support(reference: Original, photo: Original, area: Rect) -> np.ndarray:
    x, y = grids(area)
    px, py, finite = photo.placement.xy(x, y)
    image = photo.frame
    px_safe = np.clip(np.where(finite, px, 0), 0, image.width - 1)
    py_safe = np.clip(np.where(finite, py, 0), 0, image.height - 1)
    i0 = np.floor(px_safe).astype(np.int32)
    j0 = np.floor(py_safe).astype(np.int32)
    i1 = np.ceil(px_safe).astype(np.int32)
    j1 = np.ceil(py_safe).astype(np.int32)
    inside = finite & (px >= -1e-7) & (py >= -1e-7)
    inside &= (px <= image.width - 1 + 1e-7) & (py <= image.height - 1 + 1e-7)
    original_valid = image.valid
    inside &= original_valid[j0, i0] & original_valid[j0, i1]
    inside &= original_valid[j1, i0] & original_valid[j1, i1]
    return inside & reference.frame.valid[area.slices]


def _colorize_counts(count: np.ndarray, eligible: np.ndarray, maximum: int) -> np.ndarray:
    ratio = count.astype(np.float32) / maximum
    low = np.array([193, 91, 38], np.float32)
    high = np.array([33, 135, 132], np.float32)
    rgb = low + ratio[:, :, None] * (high - low)
    return rgba_values(rgb, eligible)


def coverage(reference: Original, photos: list[Original], area: Rect) -> Reading:
    stack_limit(area, len(photos))
    count = np.zeros((area.h, area.w), dtype=np.int16)
    rows = []
    result = Reading("coverage", "Aligned footprint")
    result.include(reference, *photos)
    base = reference.frame.valid[area.slices]
    base_count = int(base.sum())
    if not base_count:
        raise InputError("The marked field has no opaque reference pixels.")
    for item in photos:
        valid = absolute_support(reference, item, area)
        count += valid
        support = describe_support(valid)
        rows.append({
            "original": item.name,
            "angle_deg": item.angle,
            "pixels": support["supported_pixels"],
            "reference_fraction": round(support["supported_pixels"] / base_count, 6),
            "bounds": coverage_bounds(valid, area),
        })
        result.marks.extend(corner_trace(item.placement, item.frame.size))
    joint_mask = (count == len(photos)) & base
    any_mask = (count > 0) & base
    result.fields = {
        "photographs": len(photos),
        "reference_pixels": base_count,
        "common_pixels": int(joint_mask.sum()),
        "any_photo_pixels": int(any_mask.sum()),
        "common_bounds": coverage_bounds(joint_mask, area),
        "field": area.as_dict(),
    }
    frequency = np.bincount(count[base], minlength=len(photos) + 1)
    result.rows = rows
    result.fields["support_frequency"] = {str(i): int(n) for i, n in enumerate(frequency)}
    result.marks.insert(0, outline(area, "Reading field"))
    result.files["aligned-footprint.png"] = to_png(_colorize_counts(count, base, len(photos)))
    result.hints.append("Copper indicates low photograph coverage, teal indicates shared coverage.")
    result.scope = {"source_id": reference.id, "field": area.as_dict()}
    return result


def _difference_rgb(residual: np.ndarray, valid: np.ndarray, scale: float) -> np.ndarray:
    neutral = np.array([246, 241, 229], np.float32)
    dark = np.array([36, 96, 161], np.float32)
    light = np.array([175, 55, 36], np.float32)
    intensity = np.clip(np.abs(residual) / scale, 0, 1)[:, :, None]
    end = np.where(residual[:, :, None] < 0, dark, light)
    return rgba_values(neutral + intensity * (end - neutral), valid)


def compare(
    reference: Original,
    first: Original,
    second: Original,
    area: Rect,
    gain: float,
    limit: float,
) -> Reading:
    detail_limit(area, "a registered difference")
    a, valid_a = aligned(first.frame, first.placement, area)
    b, valid_b = aligned(second.frame, second.placement, area)
    supported = valid_a & valid_b & reference.frame.valid[area.slices]
    if not supported.any():
        raise InputError("These originals have no shared opaque support in the marked field.")
    weights = [0.2126, 0.7152, 0.0722]
    a_y = (a @ weights) / 255
    b_y = (b @ weights) / 255
    residual = (b_y - a_y) * gain
    delta = residual[supported]
    abs_residual = np.abs(residual)
    trigger = supported & (abs_residual >= limit)
    local, components = ndimage.label(trigger)
    sizes = np.bincount(local.ravel(), minlength=components + 1)
    centers = ndimage.find_objects(local)
    order = np.argsort(sizes[1:])[::-1][:10] + 1
    result = Reading("difference", "Aligned angle difference")
    result.include(reference, first, second)
    result.fields = {
        "first": first.name, "second": second.name, "field": area.as_dict(),
        "overlap": int(supported.sum()),
        "above_threshold": int(trigger.sum()),
        "minimum_median_maximum": quantiles(delta, (0, .5, 1)),
        "absolute_p50_p90_p99": quantiles(np.abs(delta), (.5, .9, .99)),
        "threshold": limit, "display_gain": gain,
    }
    result.marks.append(outline(area))
    for index in order:
        if sizes[index] < 4:
            continue
        iy, ix = centers[index - 1]
        bounds = Rect(area.x + ix.start, area.y + iy.start, ix.stop - ix.start, iy.stop - iy.start)
        score = abs_residual[local == index]
        result.marks.append(outline(bounds, f"{sizes[index]} px", "orange"))
        result.rows.append({
            "x": bounds.x, "y": bounds.y, "w": bounds.w, "h": bounds.h,
            "pixels": int(sizes[index]), "peak": round(float(score.max()), 6),
        })
    result.files["signed-difference.png"] = to_png(_difference_rgb(residual, supported, limit))
    result.hints.append("Blue means darker in the second photo. Red means brighter. Unsupported pixels are transparent.")
    result.scope = {"source_id": reference.id, "field": area.as_dict()}
    return result
