"""Image evidence for exposure failures and horizontal ruling stability."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy import ndimage, signal

from .coverage import detail_limit, stack_limit
from .geometry import aligned, coverage_bounds
from .imaging import InputError, LUMA, Rect, dot, gray_png, number, outline, quantiles, rgba_values, to_png
from .library import Original, Reading
from .optics import Lens


@dataclass(frozen=True, slots=True)
class QualityParameters:
    shadow: float
    highlight: float
    edge_area: float
    support: float

    @classmethod
    def read(cls, value: dict) -> QualityParameters:
        shadow = number(value.get("shadow_floor", .02), "shadow limit", 0, .4)
        highlight = number(value.get("highlight_ceiling", .98), "highlight limit", .6, 1)
        edge_area = number(value.get("detail_threshold", .04), "small gradient threshold", .001, .6)
        support = number(value.get("minimum_coverage", .7), "minimum valid area", .01, 1)
        return cls(shadow, highlight, edge_area, support)


def _occupancy(value: np.ndarray, mask: np.ndarray) -> float:
    return round(int(value.sum()) / max(1, int(mask.sum())), 7)


def exposure_status(
    plane: Original, photo: Original, area: Rect, values: QualityParameters,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rgb, valid = aligned(photo.frame, photo.placement, area)
    valid &= plane.frame.valid[area.slices]
    relative = rgb / 255
    lum = relative @ LUMA
    shadow = (relative.max(axis=2) <= values.shadow) & valid
    bright = (relative.max(axis=2) >= values.highlight) & valid
    interior = ndimage.binary_erosion(valid, border_value=0)
    gradient = np.hypot(ndimage.sobel(lum, axis=0) / 8, ndimage.sobel(lum, axis=1) / 8)
    high_gradient = gradient >= values.edge_area
    details = _occupancy(high_gradient & interior, interior)
    metadata = {
        "name": photo.name, "source_id": photo.id, "angle_deg": photo.angle,
        "supported_pixels": int(valid.sum()), "original_coverage": round(float(valid.mean()), 7),
        "shadow_fraction": _occupancy(shadow, valid), "bright_channel_fraction": _occupancy(bright, valid),
        "strong_detail_fraction": details,
        "gradient_p50_p90": quantiles(gradient[interior], (.5, .9)),
        "luma_p05_p50_p95": quantiles(lum[valid], (.05, .5, .95)),
        "insufficient_support": float(valid.mean()) < values.support,
    }
    return metadata, rgb, valid, shadow, bright


def capture(
    plane: Original, photo: Original, area: Rect, controls: QualityParameters,
) -> Reading:
    detail_limit(area, "native capture checks")
    metadata, image, valid, shadow, bright = exposure_status(plane, photo, area, controls)
    preview = image * .75
    preview[shadow] = [79, 94, 217]
    preview[bright] = [251, 160, 81]
    result = Reading("capture-check", "Capture exposure and detail")
    result.include(plane, photo)
    result.fields = {
        **metadata, "shadow_limit": controls.shadow, "saturation_limit": controls.highlight,
        "support_minimum": controls.support, "bounds": coverage_bounds(valid, area),
    }
    result.marks = [outline(area, "Exposure field")]
    for mask, label, tone in ((shadow, "Shadow clip", "blue"), (bright, "Channel clip", "orange")):
        comps, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(2, 2))
        boxes = ndimage.find_objects(comps)
        sizes = np.bincount(comps.ravel(), minlength=count + 1)
        for group in np.argsort(sizes[1:])[::-1][:18] + 1:
            if sizes[group] <= 3:
                continue
            sy, sx = boxes[group - 1]
            box = Rect(area.x + sx.start, area.y + sy.start, sx.stop - sx.start, sy.stop - sy.start)
            region = comps[sy, sx] == group
            peak = np.max(image[sy, sx][region], axis=0) / 255
            result.rows.append({
                "type": label, "rect": box.as_dict(),
                "pixels": int(sizes[group]), "peak_channels": np.round(peak, 5).tolist(),
            })
            result.marks.append(outline(box, label, tone))
    result.files["capture-check.png"] = to_png(rgba_values(preview, valid))
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    return result


def sweep(
    plane: Original, photos: list[Original], area: Rect, params: QualityParameters, opts: dict,
) -> Reading:
    detail_limit(area, "series capture checks")
    stack_limit(area, len(photos))
    bright_limit = number(opts.get("bright_fraction", .06), "maximum bright clipping fraction", .001, .99)
    shadow_limit = number(opts.get("shadow_fraction", .08), "maximum dark clipping fraction", .001, .99)
    min_detail = number(opts.get("minimum_detail", .03), "minimum strong edge fraction", 0, .95)
    result = Reading("capture-sweep", "Capture series exposure checks")
    result.include(plane, *photos)
    candidates = []
    for original in photos:
        row, _, _, _, _ = exposure_status(plane, original, area, params)
        reasons = []
        if row["insufficient_support"]:
            reasons.append("coverage")
        if row["bright_channel_fraction"] > bright_limit:
            reasons.append("bright clipping")
        if row["shadow_fraction"] > shadow_limit:
            reasons.append("shadow clipping")
        if row["strong_detail_fraction"] < min_detail:
            reasons.append("weak detail")
        row["retake_reasons"] = reasons
        if reasons:
            candidates.append(original.angle)
        result.rows.append(row)
    result.fields = {
        "captures": len(photos), "retake_flags": len(candidates), "retake_angles": candidates,
        "minimum_strong_edge_fraction": min_detail,
        "chart": {"points": [{"x": row["angle_deg"], "y": row["strong_detail_fraction"]}
                             for row in result.rows]},
    }
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    result.marks = [outline(area, "Capture evaluation")]
    return result


def _rib_signal(source: Original, area: Rect, lens: Lens, resolution: int) -> tuple[np.ndarray, ...]:
    if area.w < 4 * lens.pitch:
        raise InputError("Choose a calibration field at least four ribs wide.")
    frame = source.frame.field(area)
    image = frame.luminance()
    valid = frame.valid
    y, x = np.ogrid[area.y:area.bottom, area.x:area.right]
    phase = lens.phase(x, y)
    labels = np.minimum((phase * resolution).astype(np.int32), resolution - 1)
    use = labels[valid]
    mass = np.bincount(use, minlength=resolution)
    total = np.bincount(use, weights=image[valid], minlength=resolution)
    mean = np.divide(total, mass, out=np.zeros_like(total), where=mass > 0)
    variance = np.bincount(use, weights=(image[valid] - mean[use]) ** 2, minlength=resolution)
    spread = np.sqrt(np.divide(variance, mass, out=np.zeros_like(total), where=mass > 0))
    return phase, mass, mean, spread


def phase_strip(source: Original, area: Rect, lens: Lens, bins: int) -> Reading:
    detail_limit(area, "the rib intensity curve")
    phase, masses, averages, deviation = _rib_signal(source, area, lens, bins)
    active = masses > 0
    if active.sum() < 4:
        raise InputError("The marked rib phase range supplies fewer than four reusable phase bins.")
    center = (np.arange(bins) + .5) / bins
    valid_average = averages[active]
    span = float(np.ptp(valid_average))
    coefficient_input = np.interp(center, center[active], valid_average, period=1)
    spectrum = np.abs(np.fft.rfft(coefficient_input - np.mean(coefficient_input))) / bins
    result = Reading("phase-strip", "Average intensity through a lens rib")
    result.include(source)
    result.fields = {
        "selected_phase_model": lens.as_dict(), "samples_per_phase": bins,
        "dynamic_range": round(span, 6), "nonempty_bins": int(active.sum()),
        "rib_fundamental_amplitude": round(float(spectrum[1]), 7),
        "second_harmonic_amplitude": round(float(spectrum[2]), 7),
        "dominant_harmonic": int(np.argmax(spectrum[1:]) + 1),
    }
    for lane, (x, y, prop, mass) in enumerate(zip(center, averages, deviation, masses, strict=True), 1):
        result.rows.append({
            "lane": lane, "fraction_of_rib": float(x),
            "average_luma": round(float(y), 7) if mass else None,
            "sd_luma": round(float(prop), 7) if mass else None, "pixels": int(mass),
        })
    first = int(np.argmax(np.where(active, averages, -1)))
    last = int(np.argmin(np.where(active, averages, 2)))
    mark = []
    accepted = source.frame.valid[area.slices]
    for lane, kind in ((first, "Bright lane example"), (last, "Dark lane example")):
        target = center[lane]
        distance = (phase - target + .5) % 1 - .5
        row, col = np.unravel_index(np.argmin(np.where(accepted, np.abs(distance), 1)), distance.shape)
        mark.append(dot(area.x + int(col), area.y + int(row), kind, "orange"))
    result.marks = [outline(area, "Rib strip"), *mark]
    result.fields["chart"] = {
        "points": [{"x": row["fraction_of_rib"], "y": row["average_luma"]} for row in result.rows],
        "label": "Fraction across the rib",
    }
    result.scope = {"source_id": source.id, "field": area.as_dict()}
    return result
