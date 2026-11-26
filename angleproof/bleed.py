"""Estimate photographic mixing over registered artwork references."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .coverage import stack_limit
from .geometry import aligned, coverage_bounds
from .imaging import InputError, Rect, gray_png, number, outline, quantiles, srgb_to_linear
from .library import Original, Reading
from .bandbleed import (  # re-exported for callers that discover the ribbon workflow here
    calibrate_reading as calibrate_band,
    classify_arrays as classify_band_arrays,
    classify_color,
    probe_reading as probe_band,
    solve_band,
)

evaluate_color = classify_color
review_color = classify_color

# Compatibility aliases for alternate vocabulary used in operator notes.
fit_band = calibrate_band
band_calibration = calibrate_band
calibrate_strip = calibrate_band
fit_strip = calibrate_band
review_band = probe_band
check_band = probe_band
band_probe_reading = probe_band

MAX_BLEED_PIXELS = 450_000
MAX_STACK_CAPTURE = 15


@dataclass(frozen=True, slots=True)
class Artwork:
    source: Original
    rgb: np.ndarray
    support: np.ndarray


@dataclass(frozen=True, slots=True)
class Estimate:
    weights: np.ndarray
    residual: np.ndarray
    condition: np.ndarray
    good: np.ndarray


def _read_rgb(original: Original, area: Rect, allow_scaled: bool = False) -> tuple[np.ndarray, np.ndarray]:
    values, valid = aligned(original.frame, original.placement, area)
    if allow_scaled:
        values = srgb_to_linear(values / 255)
    else:
        values = values / 255
    return values, valid


def artwork_stack(references: list[Original], area: Rect, use_linear: bool) -> list[Artwork]:
    if not 2 <= len(references) <= 4:
        raise InputError("Use two, three, or four artwork views for a mix estimate.")
    if len({item.id for item in references}) != len(references):
        raise InputError("Use different originals as artwork references.")
    rows = []
    for ref in references:
        rgb, support = _read_rgb(ref, area, use_linear)
        rows.append(Artwork(ref, rgb, support))
    return rows


def _condition(colors: np.ndarray) -> np.ndarray:
    difference = colors[:, 1:] - colors[:, :1]
    singular = np.linalg.svd(difference, compute_uv=False)
    return singular[:, -1]


def _simplex(
    measured: np.ndarray,
    colors: np.ndarray,
    max_residual: float,
    min_sep: float,
) -> Estimate:
    """Fit the closest color in each small RGB convex hull."""
    count, refs, _ = colors.shape
    best_residual = np.full(count, np.inf, dtype=np.float32)
    winner = np.zeros((count, refs), dtype=np.float32)
    for size in range(1, refs + 1):
        for active in combinations(range(refs), size):
            if size == 1:
                predicted = colors[:, active[0]]
                residual = np.linalg.norm(measured - predicted, axis=1)
                improved = residual < best_residual - 1e-7
                winner[improved] = 0
                winner[improved, active[0]] = 1
            else:
                selected = colors[:, active]
                base = selected[:, 0]
                difference = selected[:, 1:] - base[:, None]
                transpose = difference.transpose(0, 2, 1)
                # Least squares in the affine subspace. Negative coefficients are excluded by checking faces.
                vectors = (measured - base)[..., None]
                a = difference @ transpose
                b = difference @ vectors
                diagonal = np.arange(size - 1)
                a[:, diagonal, diagonal] += 1e-7
                independent = np.linalg.solve(a, b)[:, :, 0]
                base_weight = 1 - independent.sum(axis=1)
                weights = np.column_stack((base_weight, independent))
                valid = (weights >= -2e-5).all(axis=1)
                weights = np.maximum(weights, 0)
                weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
                predicted = np.einsum("nkr,nk->nr", selected, weights)
                residual = np.linalg.norm(measured - predicted, axis=1)
                improved = valid & (residual < best_residual - 1e-7)
                winner[improved] = 0
                for idx, slot in enumerate(active):
                    winner[improved, slot] = weights[improved, idx]
            best_residual[improved] = residual[improved]
    condition = _condition(colors)
    good = (best_residual <= max_residual) & (condition >= min_sep)
    return Estimate(winner, best_residual, condition, good)



def _analyze(
    area: Rect, camera_rgb: np.ndarray, valid: np.ndarray, artwork: list[Artwork],
    max_residual: float, min_sep: float, intended: int,
) -> tuple[dict, list[dict], np.ndarray, np.ndarray, np.ndarray]:
    flat = np.flatnonzero(valid)
    components = [ref.rgb.reshape(-1, 3) for ref in artwork]
    measured = camera_rgb.reshape(-1, 3)
    image = np.zeros(area.area, dtype=np.float32)
    map_residual = np.zeros(area.area, dtype=np.float32)
    map_support = np.zeros(area.area, dtype=bool)
    recovered = []
    rows_reject_separation = 0
    rows_reject_residual = 0
    for start in range(0, len(flat), 22_000):
        selected = flat[start:start + 22_000]
        colors = np.stack([item[selected] for item in components], axis=1)
        estimate = _simplex(measured[selected], colors, max_residual, min_sep)
        rows_reject_separation += int((estimate.condition < min_sep).sum())
        rows_reject_residual += int(((estimate.condition >= min_sep) & (estimate.residual > max_residual)).sum())
        accepted = selected[estimate.good]
        weights = estimate.weights[estimate.good]
        map_support[accepted] = True
        image[accepted] = 1 - weights[:, intended]
        map_residual[selected] = estimate.residual
        recovered.append(weights)
    weights = np.vstack(recovered) if recovered else np.zeros((0, len(artwork)))
    totals = {
        "overlapping_pixels": int(len(flat)), "fit_pixels": len(weights),
        "too_similar_artwork_pixels": rows_reject_separation,
        "outside_mix_model_pixels": rows_reject_residual,
        "accepted_fraction": round(len(weights) / max(1, len(flat)), 7),
        "spill_p10_median_p90": quantiles(1 - weights[:, intended]),
        "residual_p50_p90": quantiles(map_residual[flat], (.5, .9)),
        "fit_bounds": coverage_bounds(map_support.reshape(valid.shape), area),
    }
    rows = [
        {"view": idx + 1, "artwork": asset.source.name, "dominant_pixels": int((weights.argmax(axis=1) == idx).sum()),
         "weight_p10_p50_p90": quantiles(weights[:, idx]), "intended": idx == intended}
        for idx, asset in enumerate(artwork)
    ]
    return totals, rows, image.reshape(valid.shape), map_residual.reshape(valid.shape), map_support.reshape(valid.shape)


def analyze(
    plane: Original,
    photo: Original,
    references: list[Original],
    area: Rect,
    intended: int,
    opts: dict,
) -> Reading:
    if area.area > MAX_BLEED_PIXELS:
        raise InputError("Limit the bleed map field to 450,000 pixels.")
    max_error = number(opts.get("max_error", .16), "maximum RGB residual", .001, 1.73)
    minimum_separation = number(opts.get("min_separation", .09), "minimum artwork separation", .001, 1.73)
    max_clip = number(opts.get("saturation_limit", .992), "saturation limit", .5, 1.0)
    use_linear = opts.get("light_space", "srgb") == "linear"
    reference_stack = artwork_stack(references, area, use_linear)
    if not 1 <= intended <= len(reference_stack):
        raise InputError("The intended view must be one of the chosen artworks.")
    rgb, photo_support = _read_rgb(photo, area, use_linear)
    supports = [base.support for base in reference_stack]
    geometric = plane.frame.valid[area.slices] & photo_support & np.logical_and.reduce(supports)
    validity = geometric & (rgb.max(axis=2) <= max_clip)
    if not np.any(validity):
        raise InputError("No original pixels are common to the input artworks and angled photograph.")
    values, rows, spill, residual, supported = _analyze(
        area, rgb, validity, reference_stack, max_error, minimum_separation, intended - 1,
    )
    result = Reading("bleed", "Visible view bleed")
    result.include(plane, photo, *references)
    result.fields = {
        **values,
        "photograph": photo.name,
        "capture_angle_deg": photo.angle,
        "intended_view": intended,
        "space": "linear RGB" if use_linear else "sRGB",
        "saturation_excluded": int((geometric & ~validity).sum()),
        "field": area.as_dict(),
        "maximum_residual": max_error,
        "minimum_separation": minimum_separation,
    }
    result.rows = rows
    result.marks = [outline(area, "Bleed map")]
    result.files["unintended-view-weight.png"] = gray_png(spill, supported)
    result.files["residual.png"] = gray_png(residual, validity, 0, max_error)
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    result.hints.append("The model estimates artwork mixtures only where the views are separable. It can exclude specular or unmodeled light.")
    return result


def sweep(
    plane: Original,
    photos: list[Original],
    references: list[Original],
    area: Rect,
    intended: int,
    opts: dict,
) -> Reading:
    if not 2 <= len(photos) <= MAX_STACK_CAPTURE:
        raise InputError("Choose between 2 and 15 observations for an angular bleed sweep.")
    stack_limit(area, len(photos) * 3)
    result = Reading("bleed-sweep", "Angular view-bleed sweep")
    result.include(plane, *photos, *references)
    for photo in sorted(photos, key=lambda p: (p.angle, p.id)):
        try:
            sample = analyze(plane, photo, references, area, intended, opts)
        except InputError as exc:
            result.rows.append({
                "capture": photo.name, "angle_deg": photo.angle, "support": 0,
                "median_spill": None, "status": str(exc),
            })
            continue
        fields = sample.fields
        result.rows.append({
            "capture": photo.name, "angle_deg": photo.angle, "support": fields["fit_pixels"],
            "median_spill": fields["spill_p10_median_p90"][1],
            "spill_p90": fields["spill_p10_median_p90"][2],
            "rejected_for_separation": fields["too_similar_artwork_pixels"],
            "rejected_as_unmodeled": fields["outside_mix_model_pixels"],
        })
    measured = [row for row in result.rows if row["median_spill"] is not None]
    result.fields = {
        "usable_captures": len(measured), "requested_captures": len(photos),
        "field": area.as_dict(), "intended_view": intended,
        "lowest_bleed_capture": min(measured, key=lambda row: row["median_spill"]) if measured else None,
        "chart": {"points": [{"x": row["angle_deg"], "y": row["median_spill"]} for row in result.rows]},
    }
    result.marks = [outline(area, "Sweep field")]
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    result.hints.append("Each photograph contributes its own fit. No unsampled angle is predicted.")
    return result
