"""Compare local impression defects across opaque aligned observations."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees

import numpy as np
from scipy import ndimage

from .coverage import detail_limit, stack_limit
from .geometry import aligned, coverage_bounds
from .imaging import InputError, LUMA, Rect, gray_png, number, outline, quantiles, rgba_values, to_png
from .library import Original, Reading


@dataclass(frozen=True, slots=True)
class DefectParameters:
    radius: float
    threshold: float
    minimum_pixels: int
    minimum_coverage: float
    polarity: str

    @classmethod
    def from_options(cls, options: dict) -> DefectParameters:
        from .imaging import integer

        tone = options.get("polarity", "both")
        if tone not in {"dark", "light", "both"}:
            raise InputError("Choose dark, light or both defect polarities.")
        return cls(
            number(options.get("radius", 5), "background radius", 1.2, 45),
            number(options.get("threshold", .09), "minimum local difference", .006, .75),
            integer(options.get("minimum_pixels", 12), "minimum defect area", 1, 10_000),
            number(options.get("minimum_coverage", .82), "minimum background support", .5, 1),
            tone,
        )


def _background(field: np.ndarray, valid: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    accumulation = ndimage.gaussian_filter(
        np.where(valid, field, 0.), radius, mode="constant", cval=0,
    )
    mass = ndimage.gaussian_filter(valid.astype(np.float32), radius, mode="constant", cval=0)
    # Compare support against the in-frame mass at the boundary of this particular image field.
    potential = ndimage.gaussian_filter(
        np.ones_like(field, dtype=np.float32), radius, mode="constant", cval=0,
    )
    fraction = mass / np.maximum(potential, 1e-7)
    return accumulation / np.maximum(mass, 1e-7), fraction


def _residual(rgb: np.ndarray, supported: np.ndarray, settings: DefectParameters) -> tuple[np.ndarray, np.ndarray]:
    y = (rgb @ LUMA).astype(np.float32) / 255
    background, base = _background(y, supported, settings.radius)
    return y - background, supported & (base >= settings.minimum_coverage)


def _masks(delta: np.ndarray, support: np.ndarray, settings: DefectParameters) -> tuple[np.ndarray, np.ndarray]:
    dark = (delta <= -settings.threshold) & support
    light = (delta >= settings.threshold) & support
    if settings.polarity == "light":
        dark.fill(False)
    if settings.polarity == "dark":
        light.fill(False)
    return dark, light


@dataclass(frozen=True, slots=True)
class Region:
    bounds: Rect
    x: float
    y: float
    pixels: int
    length: float
    width: float
    axis: float
    polarity: str
    residual: float
    percentile: float

    def row(self) -> dict:
        return {
            "bounds": self.bounds.as_dict(),
            "source_x": round(self.x, 5), "source_y": round(self.y, 5),
            "pixels": self.pixels, "polarity": self.polarity,
            "major_axis_px": round(self.length, 5), "minor_axis_px": round(self.width, 5),
            "axis_from_horizontal": round(self.axis, 5),
            "max_abs_delta": round(self.residual, 6), "p90_abs_delta": round(self.percentile, 6),
        }


def _regions_on(
    threshold: np.ndarray, strength: np.ndarray, field: Rect, minimum: int, polarity: str,
) -> tuple[list[Region], np.ndarray]:
    groups, count = ndimage.label(threshold, structure=ndimage.generate_binary_structure(2, 2))
    sizes = np.bincount(groups.ravel(), minlength=count + 1)
    slices = ndimage.find_objects(groups)
    retain = sizes >= minimum
    retain[0] = False
    result = []
    order = sorted(np.flatnonzero(retain), key=lambda idx: (-sizes[idx], idx))[:75]
    for idx in order:
        ys, xs = slices[idx - 1]
        occupied = groups[ys, xs] == idx
        y, x = np.where(occupied)
        weights = np.abs(strength[ys, xs][occupied])
        cov = np.cov(np.stack((x, y)), bias=True) if len(x) > 1 else np.zeros((2, 2))
        values, directions = np.linalg.eigh(cov + np.eye(2) / 12)
        orientation = degrees(atan2(directions[1, -1], directions[0, -1])) % 180
        left, top = field.x + xs.start, field.y + ys.start
        bbox = Rect(left, top, xs.stop - xs.start, ys.stop - ys.start)
        result.append(Region(
            bbox, float(x.mean() + left), float(y.mean() + top),
            int(sizes[idx]), 4 * float(np.sqrt(values[-1])),
            4 * float(np.sqrt(values[0])), orientation, polarity,
            float(weights.max()), float(np.quantile(weights, .9)),
        ))
    return result, retain[groups]


def _blend(
    rgb: np.ndarray, on_dark: np.ndarray, on_light: np.ndarray, eligible: np.ndarray,
) -> bytes:
    values = rgb.astype(np.float32) * .8
    for mark, color in ((on_dark, [30, 191, 202]), (on_light, [227, 111, 70])):
        values[mark] = .24 * values[mark] + .76 * np.array(color)
    return to_png(rgba_values(values, eligible))


def summarize(
    result: Reading,
    field: Rect,
    rgb: np.ndarray,
    valid: np.ndarray,
    dark: np.ndarray,
    light: np.ndarray,
    strength: np.ndarray,
    opts: DefectParameters,
) -> None:
    region_d, on_dark = _regions_on(dark, strength, field, opts.minimum_pixels, "Dark")
    region_l, on_light = _regions_on(light, strength, field, opts.minimum_pixels, "Light")
    large = sorted((*region_d, *region_l), key=lambda item: (-item.pixels, -item.residual))
    result.rows.extend(value.row() for value in large[:75])
    result.marks.extend(outline(region.bounds, region.polarity, "orange") for region in large[:40])
    result.fields.update({
        "field": field.as_dict(), "opaque_with_local_background": int(valid.sum()),
        "minimum_pixels": opts.minimum_pixels, "local_delta_threshold": opts.threshold,
        "retained_dark_area_px": int(on_dark.sum()), "retained_light_area_px": int(on_light.sum()),
        "eligible_bounds": coverage_bounds(valid, field),
        "shown_components": min(75, len(large)),
    })
    result.files["defect-overlay.png"] = _blend(rgb, on_dark, on_light, valid)


def defects(source: Original, area: Rect, parameters: DefectParameters) -> Reading:
    detail_limit(area, "a local defect map")
    img = source.frame.field(area)
    delta, support = _residual(img.rgb, img.valid, parameters)
    if not support.any():
        raise InputError("No transparent-safe neighborhood passes the background support threshold.")
    dark, light = _masks(delta, support, parameters)
    result = Reading("defects", "Local bright and dark marks")
    result.include(source)
    result.marks.append(outline(area, "Mark field"))
    summarize(result, area, img.rgb, support, dark, light, delta, parameters)
    result.fields["residual_p01_p50_p99"] = quantiles(delta[support], (.01, .5, .99))
    result.files["local-intensity-residual.png"] = gray_png(delta, support, -.3, .3)
    result.scope = {"source_id": source.id, "field": area.as_dict()}
    result.hints.append("Tint identifies pixels deviating from their local supported background. Printed artwork can appear in this map.")
    return result


def persistence(
    reference: Original, photos: list[Original], area: Rect, settings: DefectParameters,
    needed_captures: int, ratio: float,
) -> Reading:
    if len(photos) < 2 or needed_captures > len(photos):
        raise InputError("Select enough independent angle captures for the requested recurrence.")
    stack_limit(area, len(photos) * 2)
    base = reference.frame.field(area)
    dark_count = np.zeros((area.h, area.w), np.int16)
    light_count = np.zeros_like(dark_count)
    sample_count = np.zeros_like(dark_count)
    best_strength = np.zeros((area.h, area.w), np.float32)
    result = Reading("defect-persistence", "Recurring location marks")
    result.include(reference, *photos)
    witnesses = []
    for photo in photos:
        rgb, valid = aligned(photo.frame, photo.placement, area)
        delta, support = _residual(rgb, valid & base.valid, settings)
        dark, light = _masks(delta, support, settings)
        dark_count += dark
        light_count += light
        sample_count += support
        best_strength = np.maximum(best_strength, np.where(dark | light, abs(delta), 0.))
        witnesses.append({
            "source_id": photo.id, "original": photo.name, "angle_deg": photo.angle,
            "eligible_pixels": int(support.sum()), "dark_candidates": int(dark.sum()),
            "light_candidates": int(light.sum()),
        })
    eligibility = sample_count >= needed_captures
    if not eligibility.any():
        raise InputError("No locations have the requested number of supported capture neighborhoods.")
    required = np.ceil(ratio * sample_count)
    dark = eligibility & (dark_count >= required)
    light = eligibility & (light_count >= required)
    summarize(result, area, base.rgb, eligibility, dark, light, best_strength, settings)
    result.fields.update({
        "minimum_captures": needed_captures, "minimum_vote_fraction": ratio,
        "photographs": witnesses,
        "eligible_capture_support": quantiles(sample_count[eligibility], (0, .5, 1.)),
    })
    result.files["recurrence.png"] = gray_png(
        np.maximum(dark_count, light_count) / np.maximum(sample_count, 1), eligibility,
    )
    result.scope = {"source_id": reference.id, "field": area.as_dict()}
    result.hints.append("Each aligned original votes only where it supplies a local-background reading.")
    return result
