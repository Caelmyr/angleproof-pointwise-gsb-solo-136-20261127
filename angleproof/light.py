"""Camera-relative gray charts, color casts and highlight diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .coverage import detail_limit
from .geometry import aligned
from .imaging import InputError, LUMA, Rect, gray_png, number, outline, quantiles, rgba_values, to_png
from .library import Original, Reading


@dataclass(frozen=True, slots=True)
class Step:
    rectangle: Rect
    nominal: float


@dataclass(frozen=True, slots=True)
class StepReading:
    red: float
    green: float
    blue: float
    spread: float
    clipped: float
    coverage: float

    @property
    def luma(self) -> float:
        return float(np.array([self.red, self.green, self.blue]) @ LUMA)

    @property
    def color_spread(self) -> float:
        return max(self.red, self.green, self.blue) - min(self.red, self.green, self.blue)


def _chart(ramp: Rect, direction: str, levels: list[float], margin: float) -> list[Step]:
    length = ramp.w if direction == "across" else ramp.h
    if length < 7 * len(levels):
        raise InputError("The gray chart needs at least seven pixels per step in its reading direction.")
    if direction not in {"across", "down"}:
        raise InputError("Read the gray chart across or down.")
    edges = np.linspace(0, length, len(levels) + 1).astype(int)
    steps = []
    for nominal, start, end in zip(levels, edges[:-1], edges[1:], strict=True):
        trim = int((end - start) * margin)
        axis_start = int(start + trim)
        axis_size = int(end - start - 2 * trim)
        if direction == "across":
            gx, gy = ramp.x + axis_start, ramp.y + int(ramp.h * margin)
            gw, gh = axis_size, max(1, ramp.h - 2 * int(ramp.h * margin))
        else:
            gx, gy = ramp.x + int(ramp.w * margin), ramp.y + axis_start
            gw, gh = max(1, ramp.w - 2 * int(ramp.w * margin)), axis_size
        steps.append(Step(Rect(gx, gy, gw, gh), nominal))
    return steps


def _sample(reference: Original, photo: Original, region: Rect) -> StepReading | None:
    rgb, support = aligned(photo.frame, photo.placement, region)
    support &= reference.frame.valid[region.slices]
    if not support.any():
        return None
    valid = rgb[support] / 255
    mid = np.median(valid, axis=0)
    luma = valid @ LUMA
    low, high = np.quantile(luma, (.1, .9))
    clipped = (np.any(valid >= .995, axis=1) | np.all(valid <= .005, axis=1)).mean()
    return StepReading(*map(float, mid), float(high - low), float(clipped), float(support.mean()))


def _monotone_levels(
    observed: list[StepReading | None], target: list[float], coverage: float,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    # Keep distinct measured levels for a calibrated mapping. Ties cannot establish a calibration slope.
    supported = [
        (index, reading.luma, target[index])
        for index, reading in enumerate(observed)
        if reading is not None and reading.coverage >= coverage and reading.clipped <= .2
    ]
    supported.sort(key=lambda option: option[2])
    if len(supported) < 2:
        return np.array([]), np.array([]), []
    lookup: list[tuple] = []
    for row in supported:
        longest = [lookup[i] for i in range(len(lookup)) if lookup[i][-1][1] < row[1] - .006]
        best = max(longest, key=len, default=[])
        lookup.append([*best, row])
    chain = max(lookup, key=len)
    return (
        np.array([part[1] for part in chain]),
        np.array([part[2] for part in chain]),
        [part[0] for part in chain],
    )


def gray_chart(
    reference: Original,
    photograph: Original,
    chart_region: Rect,
    normalise_region: Rect,
    levels: list[float],
    direction: str,
    opts: dict,
) -> Reading:
    detail_limit(normalise_region, "the gray-chart preview")
    if len(levels) != len(set(levels)) or len(levels) < 3:
        raise InputError("Set three or more different nominal gray levels.")
    trim = number(opts.get("chart_trim", .16), "step inset", 0, .4)
    min_coverage = number(opts.get("min_step_support", .8), "minimum gray step support", .1, 1)
    steps = _chart(chart_region, direction, levels, trim)
    readings = [_sample(reference, photograph, step.rectangle) for step in steps]
    actual, target, selected = _monotone_levels(readings, levels, min_coverage)
    result = Reading("gray-chart", "Gray chart and tonal reference")
    result.include(reference, photograph)
    result.fields = {
        "photo": photograph.name, "region": chart_region.as_dict(), "direction": direction,
        "fit_steps": [idx + 1 for idx in selected],
        "expected_levels": levels,
        "fitted_range": [float(actual[0]), float(actual[-1])] if len(actual) >= 2 else None,
        "rendered": len(actual) >= 2,
    }
    result.marks = [outline(chart_region, "Gray chart"), outline(normalise_region, "Remap preview")]
    for index, (step, value) in enumerate(zip(steps, readings, strict=True)):
        result.marks.append(outline(step.rectangle, str(index + 1), "teal" if index in selected else "orange"))
        result.rows.append({
            "step": index + 1, "nominal": step.nominal, "rect": step.rectangle.as_dict(),
            "luma": round(value.luma, 7) if value else None,
            "RGB": [round(item, 7) for item in (value.red, value.green, value.blue)] if value else None,
            "color_spread": round(value.color_spread, 6) if value else None,
            "luma_p90_minus_p10": round(value.spread, 7) if value else None,
            "coverage": round(value.coverage, 6) if value else 0,
            "clipping": round(value.clipped, 6) if value else None,
            "used_for_gray_fit": index in selected,
        })
    if len(actual) >= 2:
        photo_pixels, support = aligned(photograph.frame, photograph.placement, normalise_region)
        unity = photo_pixels / 255 @ LUMA
        remapped = np.interp(unity, actual, target)
        within = support & (unity >= actual[0]) & (unity <= actual[-1])
        within &= reference.frame.valid[normalise_region.slices]
        result.fields["in_calibrated_range"] = int(within.sum())
        result.files["gray-target-remap.png"] = gray_png(remapped, within)
    result.scope = {"source_id": reference.id, "field": normalise_region.as_dict()}
    result.hints.append("The remap is transparent outside the supported observed chart interval.")
    return result


def _ring(
    source: Original,
    photo: Original,
    field: Rect,
    mark: Rect,
    brightness: float,
    channel_range: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    rgb, valid = aligned(photo.frame, photo.placement, field)
    valid &= source.frame.valid[field.slices]
    if not valid.any():
        raise InputError("This photograph has no opaque pixels in the reading field.")
    target, saturation = rgb @ LUMA / 255, np.ptp(rgb, axis=2) / 255
    high = valid & (target >= brightness) & (saturation <= channel_range)
    # A reference patch helps distinguish a globally bright print from concentrated highlights.
    patch_value = _sample(source, photo, mark)
    control = {
        "reference_rgb": [patch_value.red, patch_value.green, patch_value.blue] if patch_value else None,
        "reference_luma": round(patch_value.luma, 6) if patch_value else None,
        "reference_coverage": round(patch_value.coverage, 6) if patch_value else 0,
    }
    return rgb, valid, high, control


def highlight_map(
    plane: Original,
    photo: Original,
    area: Rect,
    control: Rect,
    brightness: float,
    chroma: float,
    min_area: int,
) -> Reading:
    detail_limit(area, "highlight mapping")
    values, valid, high, controlling = _ring(plane, photo, area, control, brightness, chroma)
    joined, count = ndimage.label(high, structure=ndimage.generate_binary_structure(2, 2))
    sizes = np.bincount(joined.ravel(), minlength=count + 1)
    intervals = ndimage.find_objects(joined)
    large = (sizes >= min_area)
    large[0] = False
    visible = large[joined]
    output = values * .6
    output[visible] = output[visible] * .2 + np.array([244, 197, 70]) * .8
    result = Reading("highlight", "Specular highlight candidates")
    result.include(plane, photo)
    result.fields = {
        **controlling, "field": area.as_dict(), "eligible": int(valid.sum()),
        "above_threshold": int(high.sum()), "retained_pixels": int(visible.sum()),
        "retained_regions": int(large.sum()), "luma_minimum": brightness, "max_channel_range": chroma,
    }
    result.marks = [outline(area, "Highlights"), outline(control, "Control neutral", "orange")]
    order = np.argsort(sizes)[::-1]
    for group in [value for value in order if large[value]][:32]:
        row, col = intervals[group - 1]
        bounds = Rect(area.x + col.start, area.y + row.start, col.stop - col.start, row.stop - row.start)
        pixels = joined[row, col] == group
        luma = (values[row, col][pixels] @ LUMA) / 255
        result.rows.append({
            "x": bounds.x, "y": bounds.y, "w": bounds.w, "h": bounds.h,
            "pixels": int(sizes[group]), "luma_quantiles": quantiles(luma),
        })
        result.marks.append(outline(bounds, "", "orange"))
    result.files["warm-overlay.png"] = to_png(rgba_values(output, valid))
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    result.hints.append("These are bright low-chroma candidates. Compare to the neutral patch and original to identify actual glare.")
    return result


def neutral_drift(
    plane: Original,
    photos: list[Original],
    regions: list[Rect],
    minimum_coverage: float,
) -> Reading:
    if not regions:
        raise InputError("Mark at least one neutral patch.")
    result = Reading("neutral", "Neutral patch color drift by angle")
    result.include(plane, *photos)
    result.marks = [outline(region, f"Neutral {index + 1}") for index, region in enumerate(regions)]
    angles = []
    for photo in sorted(photos, key=lambda item: (item.angle, item.id)):
        centers = []
        for index, crop in enumerate(regions, 1):
            stat = _sample(plane, photo, crop)
            good = stat is not None and stat.coverage >= minimum_coverage and stat.luma >= .03
            chromaticity = None
            if good:
                components = np.array([stat.red, stat.green, stat.blue]) / stat.luma
                chromaticity = np.round(components, 6).tolist()
                centers.append(components)
            result.rows.append({
                "photo": photo.name, "angle_deg": photo.angle, "patch": index,
                "support": _sample_support(stat), "neutral_ratio_rgb": chromaticity,
                "luma": round(stat.luma, 6) if stat else None,
            })
        estimate = np.median(centers, axis=0).tolist() if centers else None
        angles.append({
            "x": photo.angle, "y": round(estimate[0] - estimate[2], 6) if estimate else None,
            "median_neutral_ratio": estimate,
        })
    result.fields = {"chart": {"points": angles}, "photographs": len(photos), "neutrals": len(regions)}
    result.scope = {"source_id": plane.id}
    return result


def _sample_support(value: StepReading | None) -> float:
    return round(value.coverage, 6) if value is not None else 0
