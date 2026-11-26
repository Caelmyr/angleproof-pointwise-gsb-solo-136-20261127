"""Dark/flat capture calibration for imaging usable regions of an angle photograph."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .coverage import detail_limit, stack_limit
from .geometry import aligned
from .imaging import (
    InputError, LUMA, Rect, describe_support, gray_png, linear_to_srgb, number, outline, quantiles,
    rgba_values, srgb_to_linear, to_png,
)
from .library import Original, Reading


@dataclass(slots=True)
class Calibration:
    black: np.ndarray
    flat: np.ndarray
    effective: np.ndarray
    observed: np.ndarray
    formula_valid: np.ndarray
    darkness_valid: np.ndarray
    white_valid: np.ndarray

    @property
    def valid(self) -> np.ndarray:
        return self.observed & self.formula_valid & self.darkness_valid & self.white_valid


def _reference(plane: Original, original: Original, field: Rect) -> tuple[np.ndarray, np.ndarray]:
    rgb, valid = aligned(original.frame, original.placement, field)
    valid &= plane.frame.valid[field.slices]
    return srgb_to_linear(rgb / 255), valid


def _median_images(
    plane: Original, photos: list[Original], field: Rect, min_support: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not photos:
        raise InputError("Choose an original for this calibration role.")
    stack_limit(field, len(photos) * 4)
    levels = []
    support = []
    for shot in photos:
        rgb, real = _reference(plane, shot, field)
        levels.append(rgb)
        support.append(real)
    stacked = np.stack(levels)
    supported = np.stack(support)
    count = supported.sum(axis=0)
    masked = np.ma.array(stacked, mask=np.broadcast_to(~supported[:, :, :, None], stacked.shape))
    mid = np.ma.median(masked, axis=0).filled(0)
    return np.asarray(mid, np.float32), count >= min_support, count


def build(
    plane: Original, blacks: list[Original], whites: list[Original], field: Rect, opts: dict,
) -> Calibration:
    detail_limit(field, "camera calibration")
    black, bsupport, _ = _median_images(plane, blacks, field, (len(blacks) + 1) // 2)
    white, wsupport, _ = _median_images(plane, whites, field, (len(whites) + 1) // 2)
    response = white - black
    depth = number(opts.get("min_response", .05), "smallest useful white/black separation", .001, .9)
    high_black = number(opts.get("max_black", .17), "maximum black level", .001, .9)
    high_white = number(opts.get("max_white", .99), "maximum unclipped white level", .1, 1)
    formula_valid = response.min(axis=2) >= depth
    darkness_valid = black.max(axis=2) <= high_black
    white_valid = white.max(axis=2) <= high_white
    return Calibration(black, white, response, wsupport & bsupport, formula_valid, darkness_valid, white_valid)


def inspect_reference(
    plane: Original, dark: list[Original], light: list[Original], area: Rect, options: dict,
) -> Reading:
    data = build(plane, dark, light, area, options)
    shared = data.observed
    real = data.valid
    result = Reading("flat-check", "Calibration field support")
    result.include(plane, *dark, *light)
    result.fields = {
        "common_reference_support": describe_support(shared),
        "usable_calibration_support": describe_support(real),
        "insufficient_response": int((shared & ~data.formula_valid).sum()),
        "dark_above_limit": int((shared & ~data.darkness_valid).sum()),
        "white_above_limit": int((shared & ~data.white_valid).sum()),
        "linear_rgb_black_quantiles": quantiles((data.black @ LUMA)[shared]),
        "linear_rgb_white_quantiles": quantiles((data.flat @ LUMA)[shared]),
        "sensitivity_quantiles": quantiles((data.effective @ LUMA)[real]),
    }
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    result.marks = [outline(area, "Calibration field")]
    result.files["linear-calibration-span.png"] = gray_png(data.effective @ LUMA, shared)
    bad, count = ndimage.label(shared & ~real)
    places = ndimage.find_objects(bad)
    sizes = np.bincount(bad.ravel(), minlength=count + 1)
    for group in np.argsort(sizes[1:])[::-1][:24] + 1:
        if sizes[group] < 3:
            continue
        iy, ix = places[group - 1]
        bounds = Rect(area.x + ix.start, area.y + iy.start, ix.stop - ix.start, iy.stop - iy.start)
        selection = bad[iy, ix] == group
        responses = data.effective[iy, ix][selection]
        result.rows.append({
            "region": bounds.as_dict(), "pixels": int(sizes[group]),
            "linear_luma_response_p10_p50_p90": quantiles(responses @ LUMA),
        })
        result.marks.append(outline(bounds, "Weak field", "orange"))
    result.hints.append("The flat and black originals must share the capture exposure and placement.")
    return result


def correct(
    plane: Original, photo: Original, dark: list[Original], light: list[Original],
    field: Rect, opts: dict,
) -> Reading:
    target = number(opts.get("calibrated_white", .8), "calibrated reference white", .05, 1)
    data = build(plane, dark, light, field, opts)
    rgb, original_supported = _reference(plane, photo, field)
    valid = data.valid & original_supported
    if not valid.any():
        raise InputError("There are no jointly supported pixels for the capture and calibration originals.")
    response = np.divide(
        rgb - data.black, data.effective, out=np.zeros_like(rgb), where=(data.effective > 1e-8) & valid[:, :, None],
    )
    corrected = response * target
    floor_mask = valid & (corrected < 0).any(axis=2)
    high_mask = valid & (corrected > 1).any(axis=2)
    support = valid & ~floor_mask & ~high_mask if opts.get("mask_clipped") else valid
    output = linear_to_srgb(corrected) * 255
    difference = (corrected @ LUMA) - (rgb @ LUMA)
    result = Reading("flat-correct", "Calibrated capture preview")
    result.include(plane, photo, *dark, *light)
    result.fields = {
        "photo": photo.name,
        "reference_white": target,
        "field": field.as_dict(),
        "original_support": int(original_supported.sum()),
        "shared_calibration_support": int(valid.sum()),
        "corrected_pixels": int(support.sum()),
        "below_zero_px": int(floor_mask.sum()),
        "above_white_px": int(high_mask.sum()),
        "luma_change_p10_p50_p90": quantiles(difference[support]),
    }
    result.files["calibrated-capture.png"] = to_png(rgba_values(output, support))
    result.files["calibration-luma-delta.png"] = gray_png(difference, support, -.6, .6)
    result.marks = [outline(field, "Corrected field")]
    result.scope = {"source_id": plane.id, "field": field.as_dict()}
    result.hints.append("The PNG retains clipping information in this reading and is a separate corrected preview.")
    return result


def camera_point(
    plane: Original, photo: Original, dark: list[Original], light: list[Original],
    xy: tuple[float, float], opts: dict,
) -> Reading:
    x, y = map(round, xy)
    if not Rect(0, 0, *plane.frame.size).contains(x, y):
        raise InputError("Choose a point on the camera reference.")
    field = Rect(x, y, 1, 1)
    model = build(plane, dark, light, field, opts)
    observed, valid = _reference(plane, photo, field)
    supported = bool(model.valid[0, 0] and valid[0, 0])
    transfer = model.effective[0, 0]
    black = model.black[0, 0]
    white = model.flat[0, 0]
    color = observed[0, 0]
    white_reference = number(opts.get("calibrated_white", .8), "calibrated reference white", .05, 1)
    corrected = ((color - black) / transfer * white_reference).tolist() if supported else None
    rs = Reading("flat-pixel", "Camera correction per channel")
    rs.include(plane, photo, *dark, *light)
    rs.fields = {
        "reference_x": x, "reference_y": y,
        "calibration_supported": supported,
        "reference_captures_covered": bool(model.observed[0, 0]),
        "photo_covered": bool(valid[0, 0]),
        "linear_corrected_srgb": corrected,
    }
    for index, channel in enumerate(("red", "green", "blue")):
        rs.rows.append({
            "channel": channel,
            "original_linear": round(float(color[index]), 8) if valid[0, 0] else None,
            "black_linear": float(black[index]) if model.observed[0, 0] else None,
            "white_linear": float(white[index]) if model.observed[0, 0] else None,
            "difference": float(transfer[index]) if model.observed[0, 0] else None,
            "corrected_linear": float(corrected[index]) if supported else None,
        })
    rs.marks = [outline(field, "Camera correction point")]
    rs.scope = {"source_id": plane.id, "point": [x, y]}
    return rs
