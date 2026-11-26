"""Adopt one ribbon-wide bleed fraction and white offset, then review points.

The photographic model is deliberately small::

    observed = (1 - bleed) * intended + bleed * other + white_offset

All RGB values inside this module are normalized to the interval [0, 1].
Saturated capture channels are one-sided lower-bound evidence rather than
exact equality observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .geometry import aligned, sample as sample_registered
from .imaging import InputError, Rect, gray_png, outline
from .library import Original, Reading

EPS = 1e-7
DEFAULT_TOLERANCE = 2.0 / 255.0
DEFAULT_CLIP_LEVEL = 254.5 / 255.0
DEFAULT_COVERAGE = 0.75
MAX_PATCHES = 24
CHANNEL_NAMES = ("red", "green", "blue")


def pick_option(options: dict, names: tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        if name in options and options[name] is not None:
            return options[name]
    return default


def fraction_option(
    options: dict, names: tuple[str, ...], default: float, *, divide_above_one: bool = True,
) -> float:
    value = pick_option(options, names, default)
    if isinstance(value, bool):
        raise InputError("A color fraction must be a number.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError("A color fraction must be a number.") from exc
    if not np.isfinite(result) or result < 0:
        raise InputError("A color fraction cannot be negative.")
    # The web API normally uses normalized RGB.  Direct callers commonly pass
    # 8-bit tolerances such as 3; accept both without a separate conversion.
    if divide_above_one and result > 1.0:
        result /= 255.0
    return float(result)


def integer_option(options: dict, names: tuple[str, ...], default: int, low: int, high: int) -> int:
    value = pick_option(options, names, default)
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError("A patch count must be a whole number.") from exc
    if isinstance(value, bool) or result != float(value) or not low <= result <= high:
        raise InputError(f"A patch count must be a whole number from {low} to {high}.")
    return result


def selection_mode(options: dict) -> str:
    explicit = pick_option(options, ("selection", "prefer", "preference", "strategy", "choice", "objective", "rank"))
    if explicit is not None:
        text = str(explicit).strip().lower().replace("-", "_").replace(" ", "_")
        if text in {"support", "more", "more_patches", "max_support", "maximum_support",
                    "explained", "most", "coverage", "patch_support", "explain_more"}:
            return "support"
        if text in {"bleed", "small", "smaller", "min", "minimum", "min_bleed", "minimum_bleed",
                    "least_bleed", "small_bleed", "smaller_bleed", "low_bleed", "lower_bleed",
                    "minimum_leak", "small_leak", "evidence"}:
            return "bleed"
        raise InputError("Choose either maximum patch support or minimum bleed.")
    if pick_option(options, ("prefer_small_bleed", "smallest_bleed", "minimum_bleed", "least_bleed",
                             "prefer_smaller_ratio", "smaller_ratio", "minimize_bleed"), False):
        return "bleed"
    if pick_option(options, ("prefer_more_patches", "more_patches", "maximize_support", "most_patches",
                             "prefer_more", "maximize_explained", "more_blocks"), False):
        return "support"
    return "support"


def _rounded_color(values: np.ndarray | None) -> list[float | None]:
    if values is None or not np.all(np.isfinite(values)):
        return [None, None, None]
    return [round(float(v), 6) for v in values]


def _sample_point(source: Original, x: float, y: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    xs = np.array([[x]], dtype=np.float64)
    ys = np.array([[y]], dtype=np.float64)
    mapped_x, mapped_y, good = source.placement.xy(xs, ys)
    rgb, support = sample_registered(source.frame.rgb, source.frame.valid, mapped_x, mapped_y, good)
    return rgb / 255.0, support, float(mapped_x[0, 0]), float(mapped_y[0, 0])


@dataclass(frozen=True, slots=True)
class PatchSample:
    index: int
    rect: Rect
    coverage: float
    observed: np.ndarray
    intended: np.ndarray
    other: np.ndarray
    clipped: np.ndarray
    geometrically_supported: bool

    @property
    def missing(self) -> bool:
        return not self.geometrically_supported


def sample_patch(
    index: int,
    rect: Rect,
    plane: Original | None,
    photo: Original,
    intended: Original,
    other: Original,
    *,
    clip_level: float = DEFAULT_CLIP_LEVEL,
    minimum_coverage: float = DEFAULT_COVERAGE,
) -> PatchSample:
    photo_rgb, photo_valid = aligned(photo.frame, photo.placement, rect)
    a_rgb, a_valid = aligned(intended.frame, intended.placement, rect)
    b_rgb, b_valid = aligned(other.frame, other.placement, rect)
    valid = photo_valid & a_valid & b_valid
    if plane is not None:
        valid &= plane.frame.valid[rect.slices]
    coverage = float(valid.mean()) if rect.area else 0.0
    geometric = coverage >= minimum_coverage and int(valid.sum()) >= 4

    if valid.any():
        observed = np.median(photo_rgb[valid], axis=0) / 255.0
        a_color = np.median(a_rgb[valid], axis=0) / 255.0
        b_color = np.median(b_rgb[valid], axis=0) / 255.0
        clip_fraction = (photo_rgb[valid] / 255.0 >= clip_level).mean(axis=0)
        # A solid block is clipped in a channel when that channel is clipped
        # throughout most of its jointly supported pixels.
        clipped = clip_fraction >= 0.5
    else:
        observed = a_color = b_color = np.full(3, np.nan, dtype=np.float64)
        clipped = np.zeros(3, dtype=bool)

    return PatchSample(index, rect, coverage, observed, a_color, b_color, clipped, geometric)


def patch_interval(
    sample: PatchSample,
    bleed: float,
    white: float,
    tolerance: float,
    clip_level: float,
) -> tuple[float, float] | None:
    """Feasible bleed interval for one fixed white offset."""
    low, high = 0.0, 1.0
    o, a, b = sample.observed, sample.intended, sample.other
    for channel in range(3):
        d = float(b[channel] - a[channel])
        base = float(a[channel] + white)
        if sample.clipped[channel]:
            # The stored channel is a lower bound, not an equality target.
            rhs = float(o[channel]) - tolerance - base
            if abs(d) < EPS:
                if rhs > EPS:
                    return None
            elif d > 0:
                low = max(low, rhs / d)
            else:
                high = min(high, rhs / d)
        else:
            lower_value = float(o[channel]) - tolerance - base
            upper_value = float(o[channel]) + tolerance - base
            if abs(d) < EPS:
                if lower_value > EPS or upper_value < -EPS:
                    return None
                continue
            r1, r2 = sorted((lower_value / d, upper_value / d))
            low = max(low, r1)
            high = min(high, r2)
        if low > high + EPS:
            return None
    low = max(0.0, low)
    high = min(1.0, high)
    return (low, high) if low <= high + 1e-6 else None


def patch_fit(sample: PatchSample, bleed: float, white: float, tolerance: float, clip_level: float) -> dict:
    interval = patch_interval(sample, bleed, white, tolerance, clip_level)
    fits = interval is not None and interval[0] - 1e-6 <= bleed <= interval[1] + 1e-6
    predicted = sample.intended + bleed * (sample.other - sample.intended) + white
    unclipped = ~sample.clipped
    if unclipped.any():
        error = float(np.max(np.abs(sample.observed[unclipped] - predicted[unclipped])))
    else:
        error = 0.0
    clip_shortfall = 0.0
    for c in range(3):
        if sample.clipped[c]:
            clip_shortfall = max(clip_shortfall, float(sample.observed[c]) - tolerance - float(predicted[c]))
    return {
        "fits": bool(fits and clip_shortfall <= EPS),
        "interval": interval,
        "channel_error": round(error, 7),
        "clip_shortfall": round(max(0.0, clip_shortfall), 7),
        "predicted_rgb": _rounded_color(predicted),
    }


def _candidate_equations(samples: list[PatchSample]) -> list[tuple[float, float, int, int]]:
    equations = []
    for sample in samples:
        if sample.missing:
            continue
        for channel in range(3):
            if sample.clipped[channel]:
                continue
            d = float(sample.other[channel] - sample.intended[channel])
            y = float(sample.observed[channel] - sample.intended[channel])
            equations.append((d, y, sample.index, channel))
    return equations


def _add_candidate(bucket: dict[tuple[int, int], dict], bleed: float, white: float, source: str) -> None:
    if not np.isfinite(bleed) or not np.isfinite(white):
        return
    bleed = min(1.0, max(0.0, float(bleed)))
    white = float(white)
    key = (round(bleed, 5), round(white, 5))
    if key not in bucket:
        bucket[key] = {"bleed": key[0], "white": key[1], "sources": [source]}
    elif source not in bucket[key]["sources"]:
        bucket[key]["sources"].append(source)


def solve_band(
    samples: list[PatchSample],
    *,
    tolerance: float,
    max_white: float,
    minimum_patches: int,
    selection: str = "support",
    clip_level: float = DEFAULT_CLIP_LEVEL,
) -> dict:
    supported = [sample for sample in samples if sample.geometrically_supported]
    equations = _candidate_equations(supported)
    raw_candidates: dict[tuple[int, int], dict] = {}

    _add_candidate(raw_candidates, 0.0, 0.0, "boundary")
    _add_candidate(raw_candidates, 1.0, 0.0, "boundary")
    _add_candidate(raw_candidates, 0.0, max_white, "white-boundary")
    _add_candidate(raw_candidates, 1.0, max_white, "white-boundary")

    # Any pair of scalar channel equations d*r + w = y identifies r and w.
    for i, (d1, y1, _, _) in enumerate(equations):
        for d2, y2, _, _ in equations[i + 1:]:
            if abs(d1 - d2) > 1e-6:
                bleed = (y1 - y2) / (d1 - d2)
                white = y1 - d1 * bleed
                if -1e-6 <= white <= max_white + 1e-6:
                    _add_candidate(raw_candidates, bleed, white, "channel-pair")

        if abs(d1) > 1e-6:
            _add_candidate(raw_candidates, (y1 - 0.0) / d1, 0.0, "zero-white")
            _add_candidate(raw_candidates, (y1 - max_white) / d1, max_white, "max-white")
        _add_candidate(raw_candidates, 0.0, y1, "zero-bleed")
        _add_candidate(raw_candidates, 1.0, y1 - d1, "unit-bleed")

    if len(equations) >= 2:
        design = np.array([[d, 1.0] for d, _, _, _ in equations], dtype=np.float64)
        target = np.array([y for _, y, _, _ in equations], dtype=np.float64)
        try:
            fit, *_ = np.linalg.lstsq(design, target, rcond=None)
            _add_candidate(raw_candidates, fit[0], fit[1], "least-squares")
        except np.linalg.LinAlgError:
            pass

    candidates = []
    for candidate in raw_candidates.values():
        bleed = candidate["bleed"]
        white = candidate["white"]
        if white < -1e-6 or white > max_white + 1e-6:
            continue
        fit_rows = [(sample, patch_fit(sample, bleed, white, tolerance, clip_level)) for sample in supported]
        explained = [sample.index for sample, fit in fit_rows if fit["fits"]]
        if len(explained) < minimum_patches:
            continue
        errors = [fit["channel_error"] for _, fit in fit_rows if fit["fits"]]
        candidates.append({
            **candidate,
            "white": round(min(max_white, max(0.0, white)), 6),
            "bleed": round(bleed, 6),
            "supported_patches": len(explained),
            "patch_indexes": explained,
            "worst_channel_error": round(max(errors, default=0.0), 7),
            "mean_channel_error": round(float(np.mean(errors)) if errors else 0.0, 7),
        })

    support_ranked = sorted(
        candidates,
        key=lambda item: (-item["supported_patches"], item["worst_channel_error"],
                           item["bleed"], item["white"]),
    )
    bleed_ranked = sorted(
        candidates,
        key=lambda item: (item["bleed"], -item["supported_patches"], item["worst_channel_error"], item["white"]),
    )
    chosen = (support_ranked[0] if selection == "support" else bleed_ranked[0]) if candidates else None
    if chosen is not None:
        chosen = {**chosen, "selected": True}
        for item in candidates:
            item["selected"] = item["bleed"] == chosen["bleed"] and item["white"] == chosen["white"]
    return {
        "selection": selection,
        "candidates": support_ranked,
        "bleed_ranked_candidates": bleed_ranked,
        "selected": chosen,
        "supported_count": len(supported),
    }


def _adopted_payload(
    chosen: dict,
    options: dict,
    *,
    tolerance: float,
    max_white: float,
    minimum_patches: int,
    clip_level: float,
    photo: Original,
    intended: Original,
    other: Original,
    plane: Original | None,
    rects: list[Rect],
    samples: list[PatchSample],
) -> dict:
    bleed = chosen["bleed"]
    white = chosen["white"]
    band_rect = None
    if rects:
        left = min(item.x for item in rects)
        top = min(item.y for item in rects)
        right = max(item.right for item in rects)
        bottom = max(item.bottom for item in rects)
        band_rect = Rect(left, top, right - left, bottom - top).as_dict()
    payload = {
        "kind": "band-bleed",
        "tool": "bleed-band",
        "version": 1,
        # Primary names.
        "bleed": bleed,
        "bleed_ratio": bleed,
        "leak": bleed,
        "leak_ratio": bleed,
        "crosstalk_ratio": bleed,
        "other_weight": bleed,
        "other_ratio": bleed,
        "spill": bleed,
        "spill_ratio": bleed,
        "white": white,
        "white_offset": white,
        "white_add": white,
        "white_addition": white,
        "white_bias": white,
        "white_level": white,
        "white_veil": white,
        "flare": white,
        "white_shift": white,
        "white_rgb": [white, white, white],
        "white_offset_rgb": [white, white, white],
        "white_255": round(white * 255, 4),
        "white_offset_255": round(white * 255, 4),
        "bleed_percent": round(bleed * 100, 4),
        "common_white": white,
        "ratio": bleed,
        "offset": white,
        "tolerance": tolerance,
        "channel_tolerance": tolerance,
        "max_white": max_white,
        "white_limit": max_white,
        "minimum_patches": minimum_patches,
        "clip_level": clip_level,
        "selection": chosen.get("selection", options.get("selection", "support")),
        "supported_patches": chosen["supported_patches"],
        "patch_indexes": chosen["patch_indexes"],
        "patch_rects": [rect.as_dict() for rect in rects],
        "band_rect": band_rect,
        "ribbon_rect": band_rect,
        "photo_id": photo.id,
        "intended_id": intended.id,
        "other_id": other.id,
        "reference_ids": [intended.id, other.id],
        "source_id": photo.id,
        "plane_id": plane.id if plane is not None else None,
    }
    return payload


def calibrate_reading(
    plane: Original | None,
    photo: Original,
    references: list[Original],
    rects: list[Rect],
    options: dict,
) -> Reading:
    if len(references) != 2:
        raise InputError("Choose exactly two registered originals for band bleed calibration.")
    intended_slot = integer_option(options, ("intended", "intended_view", "base", "foreground"), 1, 1, 2)
    intended = references[intended_slot - 1]
    other = references[1 - (intended_slot - 1)]
    tolerance = fraction_option(options, ("tolerance", "channel_tolerance", "max_channel_error", "max_error", "error", "channel_error", "channel_error_tolerance", "rgb_tolerance", "max_channel_difference", "color_tolerance"), DEFAULT_TOLERANCE)
    max_white = fraction_option(options, ("max_white", "white_limit", "maximum_white", "max_white_add", "white_add_limit", "max_white_addition", "maximum_white_addition", "white_addition_limit", "white_bias_limit", "white_allowance", "allowable_white", "white_budget", "max_white_offset", "maximum_white_offset"), 0.18)
    clip_level = fraction_option(options, ("clip_level", "saturation_limit", "clipping_level", "clip_threshold"), DEFAULT_CLIP_LEVEL)
    minimum_patches = integer_option(options, ("minimum_patches", "min_patches", "minimum_support", "required_patches", "min_blocks", "minimum_blocks", "min_patch_count", "required_support", "minimum_supported_patches", "minimum_color_blocks", "min_color_blocks", "minimum_color_patches", "min_color_patches", "needed_patches", "patch_minimum", "at_least", "minimum_patch_support", "min_patch_support", "minimum_block_support", "min_block_support", "support_minimum", "minimum_supported_blocks", "minimum_support_count", "min_support_count", "required_block_count"), 2, 1, MAX_PATCHES)
    minimum_coverage = fraction_option(options, ("minimum_coverage", "min_coverage", "coverage"), DEFAULT_COVERAGE, divide_above_one=False)
    mode = selection_mode(options)

    if not 1 <= len(rects) <= MAX_PATCHES:
        raise InputError(f"Mark between 1 and {MAX_PATCHES} solid color patches.")
    samples = [
        sample_patch(i, rect, plane, photo, intended, other,
                     clip_level=clip_level, minimum_coverage=minimum_coverage)
        for i, rect in enumerate(rects, 1)
    ]
    geometric_count = sum(not sample.missing for sample in samples)
    if geometric_count < minimum_patches:
        raise InputError(
            "Both registered originals must support at least "
            f"{minimum_patches} marked patches; only {geometric_count} are supported."
        )

    solved = solve_band(
        samples, tolerance=tolerance, max_white=max_white,
        minimum_patches=minimum_patches, selection=mode, clip_level=clip_level,
    )
    chosen = solved["selected"]
    if mode == "bleed":
        evidence_floor = integer_option(
            options,
            ("evidence_patches", "sufficient_patches", "enough_patches", "min_bleed_support", "minimum_evidence"),
            minimum_patches, minimum_patches, MAX_PATCHES,
        )
        enough = [item for item in solved["bleed_ranked_candidates"] if item["supported_patches"] >= evidence_floor]
        if enough:
            chosen = {**enough[0], "selected": True}
            for item in solved["candidates"]:
                item["selected"] = item["bleed"] == chosen["bleed"] and item["white"] == chosen["white"]

    candidate_index = pick_option(options, ("candidate_index", "selected_index", "adopt_index", "choice_index"))
    if candidate_index is not None and solved["candidates"]:
        try:
            index = int(candidate_index)
        except (TypeError, ValueError) as exc:
            raise InputError("The candidate index must be a whole number.") from exc
        order_name = str(pick_option(options, ("candidate_order", "order"), "support"))
        order = solved["bleed_ranked_candidates"] if "bleed" in order_name else solved["candidates"]
        if not 0 <= index < len(order):
            raise InputError("Choose an available band calibration candidate.")
        chosen = {**order[index], "selected": True}

    explicit_bleed = pick_option(options, ("selected_bleed", "candidate_bleed", "force_bleed", "adopted_bleed", "bleed"))
    if explicit_bleed is None and "bleed_ratio" in options and isinstance(options["bleed_ratio"], (int, float)):
        explicit_bleed = options["bleed_ratio"]
    explicit_white = pick_option(options, ("selected_white", "candidate_white", "force_white", "adopted_white", "white_offset", "white"))
    if explicit_bleed is not None and explicit_white is not None:
        try:
            explicit_bleed = float(explicit_bleed)
            explicit_white = fraction_option(
                {"v": explicit_white}, ("v",), 0.0,
            ) if not isinstance(explicit_white, (int, float)) else float(explicit_white)
            if explicit_white > 1:
                explicit_white /= 255.0
        except (TypeError, ValueError) as exc:
            raise InputError("The selected bleed and white must be numbers.") from exc
        if not 0 <= explicit_bleed <= 1 or not 0 <= explicit_white <= max_white + 1e-6:
            raise InputError("The selected candidate is outside the allowed bleed or white range.")
        fits = [
            (sample, patch_fit(sample, explicit_bleed, explicit_white, tolerance, clip_level))
            for sample in samples if sample.geometrically_supported
        ]
        indexes = [sample.index for sample, fit in fits if fit["fits"]]
        if len(indexes) < minimum_patches:
            raise InputError("The explicitly selected candidate does not support the requested number of patches.")
        errors = [fit["channel_error"] for _, fit in fits if fit["fits"]]
        chosen = {
            "bleed": round(explicit_bleed, 6), "white": round(explicit_white, 6),
            "supported_patches": len(indexes), "patch_indexes": indexes,
            "worst_channel_error": round(max(errors, default=0.0), 7),
            "mean_channel_error": round(float(np.mean(errors)) if errors else 0.0, 7),
            "selected": True, "explicit": True,
        }

    result = Reading("bleed-band", "Band bleed and common white calibration")
    result.include(*([plane] if plane is not None else []), photo, intended, other)
    result.fields = {
        "patch_count": len(samples),
        "geometrically_supported_patches": geometric_count,
        "minimum_patches": minimum_patches,
        "candidate_count": len(solved["candidates"]),
        "usable": chosen is not None,
        "adopted": chosen is not None,
        "selection": mode,
        "tolerance": round(tolerance, 7),
        "max_white": round(max_white, 7),
        "clip_level": round(clip_level, 7),
        "intended_view": intended_slot,
        "intended_original": intended.name,
        "other_original": other.name,
        "photograph": photo.name,
        "candidates": solved["candidates"][:12],
        "minimum_bleed_candidate": next(iter(solved["bleed_ranked_candidates"]), None),
        "most_support_candidate": next(iter(solved["candidates"]), None),
    }

    for sample in samples:
        fit = patch_fit(sample, chosen["bleed"], chosen["white"], tolerance, clip_level) if chosen else None
        status = "missing_source" if sample.missing else ("explained" if fit and fit["fits"] else "conflict")
        result.rows.append({
            "patch": sample.index,
            **sample.rect.as_dict(),
            "status": status,
            "supported": not sample.missing,
            "support_fraction": round(sample.coverage, 6),
            "observed_rgb": _rounded_color(sample.observed),
            "intended_rgb": _rounded_color(sample.intended),
            "other_rgb": _rounded_color(sample.other),
            "clipped": bool(sample.clipped.any()),
            "clipped_rgb": [bool(x) for x in sample.clipped],
            "clipped_channels": [CHANNEL_NAMES[i] for i, value in enumerate(sample.clipped) if value],
            "explained": bool(fit and fit["fits"]),
            "channel_error": fit["channel_error"] if fit else None,
            "bleed_interval": [round(fit["interval"][0], 6), round(fit["interval"][1], 6)] if fit and fit["interval"] else None,
        })
        tone = "teal" if status == "explained" else ("orange" if status == "conflict" else "red")
        result.marks.append(outline(sample.rect, f"Patch {sample.index}: {status}", tone))

    if chosen is None:
        result.fields.update({
            "bleed": None, "bleed_ratio": None, "white": None, "white_offset": None,
        })
        result.hints.append("No common bleed and white offset explain the requested minimum number of patches.")
        result.scope = {"photo_id": photo.id}
        return result

    adopted = _adopted_payload(
        chosen, options, tolerance=tolerance, max_white=max_white,
        minimum_patches=minimum_patches, clip_level=clip_level, photo=photo,
        intended=intended, other=other, plane=plane, rects=rects, samples=samples,
    )
    result.fields.update({
        "bleed": adopted["bleed"],
        "bleed_ratio": adopted["bleed_ratio"],
        "band_bleed": adopted["bleed"],
        "band_bleed_ratio": adopted["bleed_ratio"],
        "selected_bleed": adopted["bleed"],
        "chosen_bleed": adopted["bleed"],
        "white": adopted["white"],
        "white_offset": adopted["white_offset"],
        "white_add": adopted["white_add"],
        "band_white": adopted["white"],
        "band_white_offset": adopted["white_offset"],
        "selected_white": adopted["white"],
        "chosen_white": adopted["white"],
        "white_255": adopted["white_255"],
        "white_offset_255": adopted["white_offset_255"],
        "supported_patches": chosen["supported_patches"],
        "patch_indexes": chosen["patch_indexes"],
        "adopted_values": adopted,
    })
    result.state = {
        "adopt": {
            "bleed": adopted,
            "band_bleed": adopted,
            "bleed_band": adopted,
            "bleed_calibration": adopted,
            "band_calibration": adopted,
            "leak": adopted,
            "leak_band": adopted,
            "leak_calibration": adopted,
            "crosstalk": adopted,
            "crosstalk_band": adopted,
            "strip_bleed": adopted,
            "ribbon_bleed": adopted,
            "bleed_ratio": adopted["bleed_ratio"],
            "white_offset": adopted["white_offset"],
            "white_add": adopted["white_add"],
        },
        # Per-photo settings are the natural home for a capture-specific white
        # offset; keep board aliases too for callers expecting a band setting.
        "source_settings": {
            "source_id": photo.id,
            "changes": {"bleed": adopted, "band_bleed": adopted, "bleed_calibration": adopted},
        },
    }
    result.scope = {"source_id": plane.id if plane else photo.id, "photo_id": photo.id,
                    "band": rects[0].as_dict() if len(rects) == 1 else None}
    result.hints.append("Clipped channels are used as lower-bound evidence and are not discarded.")
    return result


def classify_arrays(
    observed: np.ndarray,
    intended: np.ndarray,
    other: np.ndarray,
    valid: np.ndarray,
    clipped: np.ndarray,
    *,
    bleed: float,
    white: float,
    tolerance: float,
    clip_level: float,
) -> dict[str, np.ndarray]:
    """Vectorized adopted-model and alternative-bleed classification."""
    shape = valid.shape
    low = np.zeros(shape, dtype=np.float64)
    high = np.ones(shape, dtype=np.float64)

    for channel in range(3):
        o = observed[..., channel].astype(np.float64)
        a = intended[..., channel].astype(np.float64)
        b = other[..., channel].astype(np.float64)
        is_clip = clipped[..., channel]
        d = b - a
        base = a + white

        # Equality constraints for unclipped channels.
        lower_value = o - tolerance - base
        upper_value = o + tolerance - base
        safe_d = np.where(np.abs(d) < EPS, 1.0, d)
        candidate_low = np.where(d >= 0, lower_value / safe_d, upper_value / safe_d)
        candidate_high = np.where(d >= 0, upper_value / safe_d, lower_value / safe_d)
        zero_ok = (lower_value <= EPS) & (upper_value >= -EPS)
        tiny = np.abs(d) < EPS
        candidate_low = np.where(tiny, 0.0, candidate_low)
        candidate_high = np.where(tiny, 1.0, candidate_high)
        candidate_low = np.where(tiny & ~zero_ok, 1.0, candidate_low)
        candidate_high = np.where(tiny & ~zero_ok, 0.0, candidate_high)
        # Saturated channels have no equality constraint.
        candidate_low = np.where(is_clip, 0.0, candidate_low)
        candidate_high = np.where(is_clip, 1.0, candidate_high)
        low = np.maximum(low, candidate_low)
        high = np.minimum(high, candidate_high)

        # Saturated channels: the stored observed level is a lower bound.
        rhs = o - tolerance - base
        clip_low = np.where(d > 0, rhs / np.where(np.abs(d) < EPS, 1.0, d), 0.0)
        clip_high = np.where(d < 0, rhs / np.where(np.abs(d) < EPS, 1.0, d), 1.0)
        clip_impossible = (np.abs(d) < EPS) & (rhs > EPS)
        clip_low = np.where(is_clip, clip_low, 0.0)
        clip_high = np.where(is_clip, clip_high, 1.0)
        low = np.maximum(low, np.where(is_clip, clip_low, 0.0))
        high = np.minimum(high, np.where(is_clip, clip_high, 1.0))
        low = np.where(is_clip & clip_impossible, 1.0, low)
        high = np.where(is_clip & clip_impossible, 0.0, high)

    low = np.maximum(low, 0.0)
    high = np.minimum(high, 1.0)
    feasible = valid & (low <= high + 1e-6)
    matches = feasible & (bleed >= low - 1e-6) & (bleed <= high + 1e-6)
    alternative = valid & feasible & ~matches
    conflict = valid & ~feasible

    # Least-squares alternative estimate from unclipped channels.
    y = observed.astype(np.float64) - intended.astype(np.float64) - white
    d = other.astype(np.float64) - intended.astype(np.float64)
    unclipped = ~clipped
    numerator = np.sum(np.where(unclipped, d * y, 0.0), axis=2)
    denominator = np.sum(np.where(unclipped, d * d, 0.0), axis=2)
    interval_mid = (low + high) / 2.0
    alt = np.where(denominator > EPS, numerator / np.maximum(denominator, EPS), interval_mid)
    alt = np.clip(alt, low, high)
    alt = np.where(feasible, alt, np.nan)

    predicted = intended.astype(np.float64) + bleed * (other.astype(np.float64) - intended.astype(np.float64)) + white
    unclipped_error = np.max(
        np.where(unclipped, np.abs(observed.astype(np.float64) - predicted), 0.0), axis=2,
    )
    return {
        "low": low, "high": high, "feasible": feasible, "match": matches,
        "alternative": alternative, "conflict": conflict, "alt_bleed": alt,
        "error": unclipped_error, "predicted": predicted,
    }


def _clip_mask(rgb01: np.ndarray, valid: np.ndarray, clip_level: float) -> np.ndarray:
    clipped = (rgb01 >= clip_level) & valid[..., None]
    return clipped


def classification_png(result: dict[str, np.ndarray]) -> bytes:
    match = result["match"]
    alternative = result["alternative"]
    conflict = result["conflict"]
    height, width = match.shape
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[match] = (54, 145, 108, 220)
    rgba[alternative] = (224, 151, 55, 230)
    rgba[conflict] = (190, 65, 62, 230)
    from .imaging import to_png
    return to_png(rgba)


def classify_color(
    observed: Any,
    intended: Any,
    other: Any,
    *,
    bleed: float,
    white: float,
    tolerance: float = DEFAULT_TOLERANCE,
    clipped: Any = False,
    clip_level: float = DEFAULT_CLIP_LEVEL,
) -> dict:
    """Convenience scalar-RGB wrapper around :func:`classify_arrays`."""
    o = np.asarray(observed, dtype=np.float64).reshape(1, 1, 3)
    a = np.asarray(intended, dtype=np.float64).reshape(1, 1, 3)
    b = np.asarray(other, dtype=np.float64).reshape(1, 1, 3)
    if o.max(initial=0) > 1.0:
        o /= 255.0
    if a.max(initial=0) > 1.0:
        a /= 255.0
    if b.max(initial=0) > 1.0:
        b /= 255.0
    if clipped is False or clipped is None:
        clip_mask = (o >= clip_level)
    elif clipped is True:
        clip_mask = np.ones((1, 1, 3), dtype=bool)
    else:
        clip_mask = np.asarray(clipped, dtype=bool).reshape(1, 1, 3)
    valid = np.ones((1, 1), dtype=bool)
    result = classify_arrays(
        o, a, b, valid, clip_mask, bleed=bleed, white=white,
        tolerance=tolerance, clip_level=clip_level,
    )
    alt = float(result["alt_bleed"][0, 0])
    if result["match"][0, 0]:
        status = "match"
    elif result["alternative"][0, 0]:
        status = "alternative"
    else:
        status = "conflict"
    return {
        "status": status,
        "classification": status,
        "clipped": bool(clip_mask.any()),
        "match": status == "match",
        "alternative": status == "alternative",
        "conflict": status == "conflict",
        "alternative_bleed_ratio": None if not np.isfinite(alt) else alt,
        "predicted_rgb": result["predicted"][0, 0].tolist(),
    }


def probe_reading(
    plane: Original | None,
    photo: Original,
    intended: Original,
    other: Original,
    adopted: dict,
    *,
    rect: Rect | None = None,
    point: tuple[float, float] | None = None,
    options: dict | None = None,
) -> Reading:
    options = options or {}
    bleed = float(adopted.get("bleed_ratio", adopted.get("bleed", adopted.get("leak_ratio", adopted.get("leak")))))
    white = float(adopted.get("white_offset", adopted.get("white")))
    if bleed > 1.0:
        bleed /= 100.0
    if white > 1.0:
        white /= 255.0
    saved_tolerance = adopted.get("tolerance") or adopted.get("channel_tolerance") or DEFAULT_TOLERANCE
    saved_clip = adopted.get("clip_level") or adopted.get("saturation_limit") or DEFAULT_CLIP_LEVEL
    tolerance = fraction_option(
        options, ("tolerance", "channel_tolerance", "max_channel_error", "max_error", "error", "channel_error",
                  "channel_error_tolerance", "rgb_tolerance", "max_channel_difference", "color_tolerance"),
        float(saved_tolerance),
    )
    clip_level = fraction_option(
        options, ("clip_level", "saturation_limit"),
        float(saved_clip), divide_above_one=False,
    )

    result = Reading("bleed-probe", "Adopted band bleed review")
    result.include(*([plane] if plane is not None else []), photo, intended, other)
    result.state = {"request": options.copy()}

    if point is not None:
        x, y = point
        observed, p_valid, source_x, source_y = _sample_point(photo, x, y)
        intended_rgb, a_valid, _, _ = _sample_point(intended, x, y)
        other_rgb, b_valid, _, _ = _sample_point(other, x, y)
        valid = p_valid & a_valid & b_valid
        if plane is not None:
            plane_rgb, plane_valid, _, _ = _sample_point(plane, x, y)
            valid &= plane_valid
        else:
            plane_rgb = None
        clipped = _clip_mask(observed, valid, clip_level)
        classified = classify_arrays(
            observed, intended_rgb, other_rgb, valid, clipped,
            bleed=bleed, white=white, tolerance=tolerance, clip_level=clip_level,
        )
        ok = bool(valid[0, 0])
        if not ok:
            detailed_status = "missing_source"
            status = "missing"
        elif classified["match"][0, 0]:
            detailed_status = "matches_adopted"
            status = "match"
        elif classified["alternative"][0, 0]:
            detailed_status = "alternative_bleed"
            status = "alternative"
        else:
            detailed_status = "conflict"
            status = "conflict"
        alt_value = classified["alt_bleed"][0, 0]
        is_match = detailed_status == "matches_adopted"
        is_alternative = detailed_status == "alternative_bleed"
        is_conflict = detailed_status == "conflict"
        categories = [detailed_status]
        if row_clipped := bool(clipped[0, 0].any()):
            categories.append("clipped")
        row = {
            "categories": categories,
            "flags": {
                "clipped": row_clipped,
                "missing_source": not ok,
                "matches_adopted": is_match,
                "alternative_bleed": is_alternative,
                "conflict": is_conflict,
            },
            "x": round(float(x), 4), "y": round(float(y), 4),
            "source_x": round(source_x, 4), "source_y": round(source_y, 4),
            "status": status,
            "short_status": status,
            "detailed_status": detailed_status,
            "classification": detailed_status,
            "category": status,
            "decision": detailed_status,
            "verdict": status,
            "fit": status,
            "supported": ok,
            "has_original": ok,
            "missing": not ok,
            "missing_source": not ok,
            "missing_original": not ok,
            "clipped": row_clipped,
            "is_clipped": row_clipped,
            "clipped_rgb": [bool(v) for v in clipped[0, 0]],
            "clipped_channels": [CHANNEL_NAMES[i] for i, v in enumerate(clipped[0, 0]) if v],
            "observed_rgb": _rounded_color(observed[0, 0]),
            "intended_rgb": _rounded_color(intended_rgb[0, 0]),
            "other_rgb": _rounded_color(other_rgb[0, 0]),
            "predicted_rgb": _rounded_color(classified["predicted"][0, 0]),
            "channel_error": round(float(classified["error"][0, 0]), 7),
            "adopted_bleed": bleed,
            "adopted_white": white,
            "adopted_bleed_ratio": bleed,
            "adopted_white_offset": white,
            "adopted_white_255": round(white * 255, 4),
            "alternative_bleed_ratio": None if not np.isfinite(alt_value) else round(float(alt_value), 6),
            "alternative_ratio": None if not np.isfinite(alt_value) else round(float(alt_value), 6),
            "fitted_bleed_ratio": None if not np.isfinite(alt_value) else round(float(alt_value), 6),
            "pixel_bleed_ratio": None if not np.isfinite(alt_value) else round(float(alt_value), 6),
            "fits_alternative_bleed": is_alternative,
            "can_fit_alternative": is_alternative,
            "alternative": is_alternative,
            "matches_adopted": is_match,
            "matches": is_match,
            "match": is_match,
            "conforms": is_match,
            "ok": is_match,
            "conflicts_with_adopted": is_conflict,
            "conflict": is_conflict,
            "conflicts": is_conflict,
        }
        result.rows.append(row)
        result.fields = {**row, "point": [x, y], "mode": "point"}
        result.marks = [{"kind": "point", "x": x, "y": y, "label": detailed_status, "tone": "teal" if is_match else "orange"}]
        result.scope = {"photo_id": photo.id, "point": [x, y]}
        return result

    if rect is None:
        raise InputError("Mark a point or rectangle to review against the adopted band bleed.")
    if rect.area > 450_000:
        raise InputError("Limit an adopted bleed review rectangle to 450,000 pixels.")

    p_rgb, p_valid = aligned(photo.frame, photo.placement, rect)
    a_rgb, a_valid = aligned(intended.frame, intended.placement, rect)
    b_rgb, b_valid = aligned(other.frame, other.placement, rect)
    valid = p_valid & a_valid & b_valid
    if plane is not None:
        valid &= plane.frame.valid[rect.slices]
    observed = p_rgb / 255.0
    intended_rgb = a_rgb / 255.0
    other_rgb = b_rgb / 255.0
    clipped = _clip_mask(observed, valid, clip_level)
    classified = classify_arrays(
        observed, intended_rgb, other_rgb, valid, clipped,
        bleed=bleed, white=white, tolerance=tolerance, clip_level=clip_level,
    )
    total = int(rect.area)
    counts = {
        "total_pixels": total,
        "supported_pixels": int(valid.sum()),
        "missing_source_pixels": int((~valid).sum()),
        "clipped_pixels": int((clipped.any(axis=2) & valid).sum()),
        "matches_adopted_pixels": int(classified["match"].sum()),
        "alternative_bleed_pixels": int(classified["alternative"].sum()),
        "conflict_pixels": int(classified["conflict"].sum()),
    }
    alt_values = classified["alt_bleed"][classified["alternative"]]
    errors = classified["error"][valid]
    result.fields = {
        "mode": "rect",
        "field": rect.as_dict(),
        **counts,
        "match": counts["matches_adopted_pixels"],
        "matches": counts["matches_adopted_pixels"],
        "matching_pixels": counts["matches_adopted_pixels"],
        "matched_pixels": counts["matches_adopted_pixels"],
        "consistent_pixels": counts["matches_adopted_pixels"],
        "ok_pixels": counts["matches_adopted_pixels"],
        "alternative": counts["alternative_bleed_pixels"],
        "alternate_pixels": counts["alternative_bleed_pixels"],
        "alternative_bleed_pixel_count": counts["alternative_bleed_pixels"],
        "other_bleed_pixels": counts["alternative_bleed_pixels"],
        "conflict": counts["conflict_pixels"],
        "conflicting_pixels": counts["conflict_pixels"],
        "mismatch_pixels": counts["conflict_pixels"],
        "clipped": counts["clipped_pixels"],
        "missing": counts["missing_source_pixels"],
        "missing_pixels": counts["missing_source_pixels"],
        "missing_original_pixels": counts["missing_source_pixels"],
        "match_pixels": counts["matches_adopted_pixels"],
        "alternative_pixels": counts["alternative_bleed_pixels"],
        "conflict_pixels_total": counts["conflict_pixels"],
        "clipped_pixels_total": counts["clipped_pixels"],
        "supported_fraction": round(counts["supported_pixels"] / max(1, total), 7),
        "match_fraction": round(counts["matches_adopted_pixels"] / max(1, counts["supported_pixels"]), 7),
        "matches_fraction": round(counts["matches_adopted_pixels"] / max(1, counts["supported_pixels"]), 7),
        "alternative_fraction": round(counts["alternative_bleed_pixels"] / max(1, counts["supported_pixels"]), 7),
        "conflict_fraction": round(counts["conflict_pixels"] / max(1, counts["supported_pixels"]), 7),
        "alternative_bleed_p10_median_p90": [None, None, None] if alt_values.size == 0 else [
            round(float(v), 6) for v in np.quantile(alt_values, (0.1, 0.5, 0.9))
        ],
        "error_p50_p90": [None, None] if errors.size == 0 else [
            round(float(v), 6) for v in np.quantile(errors, (0.5, 0.9))
        ],
        "adopted_bleed": round(bleed, 6),
        "adopted_white": round(white, 6),
        "tolerance": round(tolerance, 7),
        "clipped_channel_pixels": {
            CHANNEL_NAMES[c]: int((clipped[..., c] & valid).sum()) for c in range(3)
        },
        "clipped_match_pixels": int((classified["match"] & clipped.any(axis=2)).sum()),
        "clipped_alternative_pixels": int((classified["alternative"] & clipped.any(axis=2)).sum()),
        "clipped_conflict_pixels": int((classified["conflict"] & clipped.any(axis=2)).sum()),
        "unclipped_match_pixels": int((classified["match"] & ~clipped.any(axis=2)).sum()),
        "unclipped_alternative_pixels": int((classified["alternative"] & ~clipped.any(axis=2)).sum()),
        "unclipped_conflict_pixels": int((classified["conflict"] & ~clipped.any(axis=2)).sum()),
    }
    result.rows = [
        {"status": "match", "classification": "matches_adopted", "pixels": counts["matches_adopted_pixels"]},
        {"status": "alternative", "classification": "alternative_bleed", "pixels": counts["alternative_bleed_pixels"]},
        {"status": "conflict", "classification": "conflict", "pixels": counts["conflict_pixels"]},
        {"status": "clipped", "classification": "clipped", "pixels": counts["clipped_pixels"]},
        {"status": "missing", "classification": "missing_source", "pixels": counts["missing_source_pixels"]},
    ]
    alt_map = np.nan_to_num(classified["alt_bleed"], nan=0.0).astype(np.float32)
    result.files = {
        "classification.png": classification_png(classified),
        "adopted-error.png": gray_png(classified["error"], valid, 0, max(tolerance * 4, 0.08)),
        "fitted-bleed.png": gray_png(alt_map, classified["feasible"], 0, 1),
        "bleed-difference.png": gray_png(
            np.abs(classified["alt_bleed"] - bleed).astype(np.float32),
            classified["alternative"], 0, 1,
        ),
        "match.png": gray_png(np.ones_like(classified["match"], dtype=np.float32), classified["match"]),
        "alternative-bleed.png": gray_png(
            np.nan_to_num(classified["alt_bleed"], nan=0.0).astype(np.float32),
            classified["alternative"], 0, 1,
        ),
        "conflict.png": gray_png(np.ones_like(classified["conflict"], dtype=np.float32), classified["conflict"]),
        "clipped.png": gray_png(clipped.any(axis=2).astype(np.float32), clipped.any(axis=2) & valid),
        "missing-source.png": gray_png(np.ones(valid.shape, dtype=np.float32), ~valid),
    }
    result.marks = [outline(rect, "Adopted bleed review")]
    result.scope = {"photo_id": photo.id, "field": rect.as_dict()}
    result.hints.append("Clipped pixels are evaluated with one-sided channel bounds; clipping is also mapped separately.")
    return result
