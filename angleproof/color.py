"""Camera RGB color checks and a Lab comparison after geometric placement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .coverage import detail_limit, stack_limit
from .geometry import aligned
from .grayscale import apply_correction, common_range_mask, photo_entry
from .imaging import InputError, LUMA, Rect, gray_png, number, outline, quantiles, rgba_values, srgb_to_linear, to_png
from .library import Original, Reading

_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float32)
_WHITE = np.array([.95047, 1., 1.08883], dtype=np.float32)


@dataclass(frozen=True, slots=True)
class ColorPair:
    a: np.ndarray
    b: np.ndarray
    valid: np.ndarray


def lab(rgb: np.ndarray) -> np.ndarray:
    xyz = (srgb_to_linear(np.clip(rgb, 0, 1)) @ _XYZ.T) / _WHITE
    delta = 6 / 29
    f = np.where(xyz > delta ** 3, np.cbrt(xyz), xyz / (3 * delta ** 2) + 4 / 29)
    l = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack((l, a, b), axis=-1)


def _white_balance(rgb: np.ndarray, check: np.ndarray) -> tuple[np.ndarray, list[float]]:
    point = np.median(check, axis=0)
    if point.min() < .045 or point.max() > .99:
        raise InputError("Choose an unclipped midtone neutral reference.")
    factor = np.exp(np.log(point).mean()) / point
    return np.clip(rgb * factor, 0, 1), factor.tolist()


def _grayscale_entries(
    grayscale: dict | None, plane: Original, first: Original, second: Original,
) -> tuple[dict | None, dict | None]:
    if not grayscale:
        return None, None
    if grayscale.get("plane_id") != plane.id:
        raise InputError("The adopted gray-scale chain belongs to another reference plane.")
    entry_a = photo_entry(grayscale, first.id)
    entry_b = photo_entry(grayscale, second.id)
    if entry_a is None or entry_b is None:
        missing = first.name if entry_a is None else second.name
        raise InputError(
            f"{missing} is not part of the adopted gray-scale chain. "
            "Adopt a chain that covers both photographs or remove the adopted gray scale."
        )
    return entry_a, entry_b


def _compare(
    plane: Original, a: Original, b: Original, area: Rect, neutral: Rect | None,
    grayscale: dict | None = None,
) -> tuple[ColorPair, dict, dict | None]:
    detail_limit(area, "color comparison")
    first, a_valid = aligned(a.frame, a.placement, area)
    second, b_valid = aligned(b.frame, b.placement, area)
    common = plane.frame.valid[area.slices] & a_valid & b_valid
    if not common.any():
        raise InputError("The original images do not share valid color samples in the field.")
    first, second = first / 255, second / 255
    balance = {}
    if neutral:
        check_a, check_b = aligned(a.frame, a.placement, neutral), aligned(b.frame, b.placement, neutral)
        scope = check_a[1] & check_b[1] & plane.frame.valid[neutral.slices]
        if scope.sum() < 8:
            raise InputError("Use at least eight shared neutral pixels in both originals.")
        first, factor_a = _white_balance(first, check_a[0][scope] / 255)
        second, factor_b = _white_balance(second, check_b[0][scope] / 255)
        balance = {"first_RGB_gains": factor_a, "second_RGB_gains": factor_b, "neutral_field": neutral.as_dict()}

    range_info = None
    valid = common
    entry_a, entry_b = _grayscale_entries(grayscale, plane, a, b)
    if entry_a is not None:
        first = apply_correction(first, entry_a)
        second = apply_correction(second, entry_b)
        luma_a = first @ LUMA
        luma_b = second @ LUMA
        in_range, shared = common_range_mask(luma_a, luma_b, entry_a, entry_b, grayscale["levels"])
        valid = common & in_range
        range_info = {
            "shared_levels": shared,
            "corrected_photos": [
                {"photo": a.name, "gain": entry_a["gain"], "offset": entry_a["offset"],
                 "retained_levels": entry_a["retained_levels"]},
                {"photo": b.name, "gain": entry_b["gain"], "offset": entry_b["offset"],
                 "retained_levels": entry_b["retained_levels"]},
            ],
            "no_common_range_pixels": int((common & ~in_range).sum()),
            "common_range_pixels": int(valid.sum()),
            "support_pixels": int(common.sum()),
            "outside_mask": common & ~in_range,
        }
    return ColorPair(lab(first), lab(second), valid), balance, range_info


def difference(pixels: ColorPair, ignore_brightness: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    delta = pixels.b - pixels.a
    dl = delta[:, :, 0]
    dc = np.linalg.norm(delta[:, :, 1:], axis=2)
    score = dc if ignore_brightness else np.hypot(dl, dc)
    return dl, dc, score


def _color_overlay(distances: np.ndarray, valid: np.ndarray, cutoff: float) -> bytes:
    ratio = np.clip(distances / (cutoff * 2), 0, 1)
    first, middle, last = np.array([40, 119, 122]), np.array([246, 206, 99]), np.array([203, 77, 58])
    rgb = np.where(
        ratio[:, :, None] < .5,
        first + 2 * ratio[:, :, None] * (middle - first),
        middle + (ratio[:, :, None] * 2 - 1) * (last - middle),
    )
    return to_png(rgba_values(rgb, valid))


def _component_tables(
    area: Rect, reading: Reading, mask: np.ndarray, scores: np.ndarray,
) -> None:
    labels, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(2, 2))
    sections = ndimage.find_objects(labels)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    for item in np.argsort(sizes[1:])[::-1][:25] + 1:
        if sizes[item] < 4:
            continue
        ys, xs = sections[item - 1]
        bounds = Rect(area.x + xs.start, area.y + ys.start, xs.stop - xs.start, ys.stop - ys.start)
        segment = labels[ys, xs] == item
        values = scores[ys, xs][segment]
        reading.rows.append({
            "field": bounds.as_dict(), "pixels": int(sizes[item]),
            "distance_median": round(float(np.median(values)), 5), "distance_max": round(float(values.max()), 5),
        })
        reading.marks.append(outline(bounds, "Color drift", "orange"))


def _no_range_overlay(outside: np.ndarray, support: np.ndarray) -> bytes:
    rgb = np.zeros((*outside.shape, 3), dtype=np.uint8)
    rgb[outside] = np.array([132, 118, 104], dtype=np.uint8)
    return to_png(rgba_values(rgb, support))


def compare(
    plane: Original, first: Original, second: Original, area: Rect,
    neutral: Rect | None, cutoff: float, chroma_only: bool,
    grayscale: dict | None = None,
) -> Reading:
    pixels, balance, range_info = _compare(plane, first, second, area, neutral, grayscale)
    dl, dc, total = difference(pixels, chroma_only)
    valid = pixels.valid
    high = (total >= cutoff) & valid
    reading = Reading("color-shift", "View color shift in Lab")
    reading.include(plane, first, second)
    reading.fields = {
        "first": first.name, "second": second.name, "field": area.as_dict(), "support": int(valid.sum()),
        "luma_signed_p10_median_p90": quantiles(dl[valid]),
        "ab_distance_p10_median_p90": quantiles(dc[valid]),
        "score_p10_median_p90": quantiles(total[valid]),
        "metric": "a*b* only" if chroma_only else "CIE76 distance",
        "over_limit": int(high.sum()), "distance_limit": cutoff, **balance,
    }
    reading.marks = [outline(area, "Color check")]
    if neutral:
        reading.marks.append(outline(neutral, "Neutral reference"))
    _component_tables(area, reading, high, total)
    reading.files["color-distance.png"] = _color_overlay(total, valid, cutoff)
    reading.files["signed-luminance-change.png"] = gray_png(dl, valid, -30, 30)
    reading.scope = {"source_id": plane.id, "field": area.as_dict()}
    if range_info is not None:
        reading.fields["grayscale_chain"] = True
        reading.fields["shared_bracketing_levels"] = range_info["shared_levels"]
        reading.fields["corrections"] = range_info["corrected_photos"]
        reading.fields["no_common_range_pixels"] = range_info["no_common_range_pixels"]
        reading.fields["common_range_pixels"] = range_info["common_range_pixels"]
        reading.files["no-common-range.png"] = _no_range_overlay(
            range_info["outside_mask"], range_info["outside_mask"],
        )
        reading.hints.append(
            "Each photograph uses its single adopted gray-scale correction. A color difference is reported only "
            "where both originals have real pixel readings and both corrected values are bracketed by the same "
            "pair of actually measured shared gray levels; other pixels are marked as no common range."
        )
        if not valid.any():
            reading.hints.append("No pixel shares a common bracketed gray-scale range in this field.")
    else:
        reading.hints.append("This is a relative D65/sRGB comparison of camera originals. Process ink color requires a calibrated instrument.")
    return reading


def sweep(
    plane: Original, first: Original, photos: list[Original], area: Rect,
    neutral: Rect | None, opts: dict,
) -> Reading:
    stack_limit(area, len(photos) * 2)
    chroma_only = bool(opts.get("chroma_only", False))
    limit = number(opts.get("threshold", 8), "color distance limit", .1, 90)
    result = Reading("color-sweep", "Color shift over capture angles")
    result.include(plane, first, *photos)
    for photo in photos:
        row = {"capture": photo.name, "angle_deg": photo.angle, "source_id": photo.id}
        try:
            pixels, balance, _range = _compare(plane, first, photo, area, neutral)
        except InputError as exc:
            result.rows.append({**row, "error": str(exc), "support": 0, "median": None})
            continue
        _, _, score = difference(pixels, chroma_only)
        valid = pixels.valid
        clean = score[valid]
        result.rows.append({
            **row, "support": int(valid.sum()), "median": round(float(np.median(clean)), 6),
            "p90": round(float(np.quantile(clean, .9)), 6),
            "fraction_above_limit": round(float((clean >= limit).mean()), 6),
            **balance,
        })
    result.fields = {
        "base_original": first.name, "photos_with_support": sum(item["support"] > 0 for item in result.rows),
        "metric": "a*b* only" if chroma_only else "CIE76 distance",
        "threshold": limit,
        "chart": {"points": [{"x": row["angle_deg"], "y": row["median"]} for row in result.rows]},
    }
    result.marks = [outline(area, "Color check")]
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    return result
