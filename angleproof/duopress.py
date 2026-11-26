"""Shared vertical trim planning for two back-to-back flat scans.

The module is intentionally coordinate explicit.  Board coordinates are
physical millimetres from the marked flip edge/common top.  Each original is
mapped with its own adopted ruler; rasters are never rescaled to one another.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from bisect import bisect_right
from math import ceil, floor, isfinite
from typing import Any, Iterable

import numpy as np

from .imaging import InputError, Rect, dot, outline, segment, to_png
from .library import Original, Reading
from .optics import Lens
from .press import Page, Pdf, Sheet, _render_pages


# ---------------------------------------------------------------------------
# Small numeric and interval helpers
# ---------------------------------------------------------------------------

def _float(value: Any, label: str, *, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool):
        raise InputError(f"{label} must be a number.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError(f"{label} must be a number.") from exc
    if not isfinite(result):
        raise InputError(f"{label} must be finite.")
    if low is not None and result < low:
        raise InputError(f"{label} must be at least {low:g}.")
    if high is not None and result > high:
        raise InputError(f"{label} must be at most {high:g}.")
    return result


def _first(mapping: dict, keys: Iterable[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _as_y(value: Any, label: str) -> float:
    if isinstance(value, dict):
        if "first" in value and "last" in value:
            return (_as_y(value["first"], label) + _as_y(value["last"], label)) / 2
        value = _first(value, ("y", "top", "bottom", "value", "y_px", "top_y"), None)
    elif isinstance(value, (list, tuple)):
        if len(value) == 2 and isinstance(value[0], (list, tuple, dict)):
            return (_as_y(value[0], label) + _as_y(value[1], label)) / 2
        if len(value) != 2:
            raise InputError(f"{label} must be a coordinate or y value.")
        value = value[1]
    return _float(value, label)


def _as_x(value: Any, label: str) -> float:
    if isinstance(value, dict):
        if "first" in value and "last" in value:
            return (_as_x(value["first"], label) + _as_x(value["last"], label)) / 2
        value = _first(value, ("x", "hinge_x", "edge_x", "value", "x_px", "flip_x"), None)
    elif isinstance(value, (list, tuple)):
        if len(value) == 2 and isinstance(value[0], (list, tuple, dict)):
            return (_as_x(value[0], label) + _as_x(value[1], label)) / 2
        if len(value) != 2:
            raise InputError(f"{label} must be a coordinate or x value.")
        value = value[0]
    return _float(value, label)


def _pair(value: Any, label: str) -> tuple[float, float]:
    if isinstance(value, dict):
        lo = _first(value, ("min", "minimum", "left", "start", "lo", "x", "from", "min_mm", "x0"))
        hi = _first(value, ("max", "maximum", "right", "end", "hi", "to", "max_mm", "x1"))
        if (lo is None or hi is None) and value.get("w") is not None and value.get("x") is not None:
            lo, hi = value.get("x"), float(value["x"]) + float(value["w"])
        if lo is not None and hi is not None:
            return _float(lo, label + " minimum"), _float(hi, label + " maximum")
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise InputError(f"{label} must contain a minimum and maximum.")
    lo = _float(value[0], label + " minimum")
    hi = _float(value[1], label + " maximum")
    if lo > hi:
        raise InputError(f"{label} minimum must not exceed maximum.")
    return lo, hi


def merge_intervals(intervals: Iterable[tuple[float, float]], eps: float = 1e-9) -> list[tuple[float, float]]:
    ordered = sorted((min(a, b), max(a, b)) for a, b in intervals if b + eps >= a)
    result: list[list[float]] = []
    for lo, hi in ordered:
        if not result or lo > result[-1][1] + eps:
            result.append([lo, hi])
        elif hi > result[-1][1]:
            result[-1][1] = hi
    return [(lo, hi) for lo, hi in result]


def intersect_intervals(
    first: Iterable[tuple[float, float]], second: Iterable[tuple[float, float]], eps: float = 1e-9,
) -> list[tuple[float, float]]:
    a = merge_intervals(first, eps)
    b = merge_intervals(second, eps)
    i = j = 0
    out: list[tuple[float, float]] = []
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if lo <= hi + eps:
            if out and lo <= out[-1][1] + eps:
                out[-1] = (out[-1][0], max(out[-1][1], hi))
            else:
                out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return merge_intervals(out, eps)


def shift_intervals(intervals: Iterable[tuple[float, float]], delta: float) -> list[tuple[float, float]]:
    return [(lo + delta, hi + delta) for lo, hi in intervals]


def clip_intervals(
    intervals: Iterable[tuple[float, float]], bounds: tuple[float, float],
) -> list[tuple[float, float]]:
    return intersect_intervals(intervals, [bounds])


def interval_contains(intervals: Iterable[tuple[float, float]], value: float, eps: float = 1e-8) -> bool:
    return any(lo - eps <= value <= hi + eps for lo, hi in intervals)


def union_contains(value: float, intervals: list[tuple[float, float]], eps: float = 1e-8) -> bool:
    starts = [item[0] for item in intervals]
    index = bisect_right(starts, value + eps) - 1
    return any(lo - eps <= value <= hi + eps for lo, hi in intervals[max(0, index - 1):index + 2])


def project_interval(value: float, interval: tuple[float, float]) -> float:
    lo, hi = interval
    return min(hi, max(lo, value))


def project_union(value: float, intervals: list[tuple[float, float]]) -> float | None:
    if not intervals:
        return None
    starts = [item[0] for item in intervals]
    index = bisect_right(starts, value) - 1
    candidates = []
    for j in (index - 1, index, index + 1):
        if 0 <= j < len(intervals):
            lo, hi = intervals[j]
            candidates.append(min(hi, max(lo, value)))
    return min(candidates, key=lambda item: abs(item - value))


def best_shift_for_u(
    u: float,
    q_intervals: list[tuple[float, float]],
    shift_bounds: tuple[float, float],
    home: float,
    eps: float = 1e-9,
) -> tuple[float, float] | None:
    """Return (best b, q=b-u) for fixed u under q and clamp constraints."""
    b0, b1 = shift_bounds
    q_min, q_max = b0 - u, b1 - u
    if q_min > q_max + eps:
        return None
    target_q = home - u
    starts = [item[0] for item in q_intervals]
    indices = set()
    for value in (target_q, q_min, q_max):
        index = bisect_right(starts, value) - 1
        indices.update((index - 1, index, index + 1))
    best_q = None
    best_distance = float("inf")
    for j in indices:
        if not 0 <= j < len(q_intervals):
            continue
        lo, hi = q_intervals[j]
        clo, chi = max(lo, q_min), min(hi, q_max)
        if clo > chi + eps:
            continue
        q = min(chi, max(clo, target_q))
        distance = abs(q - target_q)
        if distance < best_distance - 1e-12:
            best_distance = distance
            best_q = q
    if best_q is None:
        return None
    b = u + best_q
    return b, best_q


def home_sum_u(
    u_range: tuple[float, float],
    q_intervals: list[tuple[float, float]],
    home: float,
) -> float | None:
    """Pick a u in range for which some q makes u+q=home, if possible."""
    u0, u1 = u_range
    target_q_range = (home - u1, home - u0)
    projection = project_union((target_q_range[0] + target_q_range[1]) / 2, q_intervals)
    if projection is None:
        return None
    # Find an interval overlapping the required q range.
    starts = [item[0] for item in q_intervals]
    index = bisect_right(starts, target_q_range[1]) - 1
    for j in (index - 1, index, index + 1):
        if not 0 <= j < len(q_intervals):
            continue
        q0, q1 = q_intervals[j]
        q_lo = max(q0, target_q_range[0])
        q_hi = min(q1, target_q_range[1])
        if q_lo <= q_hi + 1e-9:
            u_lo = max(u0, home - q1)
            u_hi = min(u1, home - q0)
            if u_lo <= u_hi + 1e-9:
                return (u_lo + u_hi) / 2
    return None


# ---------------------------------------------------------------------------
# Side calibration and coverage
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SideGeometry:
    side: str
    source: Original
    px_per_mm: float
    lens: Lens
    hinge_x: float
    top_y: float
    bottom_y: float
    seam_phase: float = 0.5

    @property
    def height_mm(self) -> float:
        return (self.bottom_y - self.top_y) / self.px_per_mm

    def x_to_t(self, x: float) -> float:
        return (x - self.hinge_x) / self.px_per_mm

    def t_to_x(self, t_mm: float) -> float:
        return self.hinge_x + self.px_per_mm * t_mm

    def y_to_v(self, y: float) -> float:
        return (y - self.top_y) / self.px_per_mm

    def v_to_y(self, v_mm: float) -> float:
        return self.top_y + self.px_per_mm * v_mm

    def seam_signed_error_mm(self, x: float, y: float) -> float:
        """Signed distance to the nearest periodic seam, in millimetres."""
        z = float(self.lens.coordinate(x, y)) - self.seam_phase
        nearest = floor(z + 0.5)
        return (z - nearest) * self.lens.pitch / self.px_per_mm

    def coverage_intervals(self) -> list[tuple[float, float]]:
        """Continuous x-edge positions whose full marked y span is opaque.

        A pixel centre is an integer; its closed pixel cell in this coordinate
        convention is [ix-.5, ix+.5].  Adjacent fully supported columns form a
        merged interval.
        """
        frame = self.source.frame
        height, width = frame.height, frame.width
        y_first = int(floor(min(self.top_y, self.bottom_y) + 0.5))
        y_last = int(floor(max(self.top_y, self.bottom_y) + 0.5))
        y_first = max(0, min(height - 1, y_first))
        y_last = max(0, min(height - 1, y_last))
        if y_last < y_first:
            y_first, y_last = y_last, y_first
        valid = frame.valid[y_first:y_last + 1, :]
        if valid.size == 0:
            return []
        columns = np.all(valid, axis=0)
        intervals: list[tuple[float, float]] = []
        ix = 0
        while ix < width:
            if not bool(columns[ix]):
                ix += 1
                continue
            start = ix
            while ix + 1 < width and bool(columns[ix + 1]):
                ix += 1
            intervals.append((start - 0.5, ix + 0.5))
            ix += 1
        k = self.px_per_mm
        hx = self.hinge_x
        return merge_intervals(((x0 - hx) / k, (x1 - hx) / k) for x0, x1 in intervals)

    def seam_intervals(self, tolerance_mm: float) -> list[tuple[float, float]]:
        """All t-mm intervals where a vertical line stays within tolerance."""
        p = self.lens.pitch
        if p <= 0:
            raise InputError("The adopted lens pitch must be positive.")
        # A generous index range covering the whole oriented original.
        x_limit = max(abs(-0.5 - self.hinge_x), abs(self.source.frame.width - .5 - self.hinge_x))
        t_limit = x_limit / self.px_per_mm + tolerance_mm + 5 * p / self.px_per_mm
        y0, y1 = self.top_y, self.bottom_y
        lo_index = floor(min(
            self.lens.coordinate(self.t_to_x(-t_limit), y0),
            self.lens.coordinate(self.t_to_x(-t_limit), y1),
        )) - 2 - int(self.seam_phase)
        hi_index = ceil(max(
            self.lens.coordinate(self.t_to_x(t_limit), y0),
            self.lens.coordinate(self.t_to_x(t_limit), y1),
        )) + 2 - int(self.seam_phase)
        intervals: list[tuple[float, float]] = []
        k = self.px_per_mm
        for index in range(lo_index, hi_index + 1):
            n_phase = index + self.seam_phase
            t_top = (self.lens.offset + self.lens.slope * y0 + n_phase * p - self.hinge_x) / k
            t_bottom = (self.lens.offset + self.lens.slope * y1 + n_phase * p - self.hinge_x) / k
            lo = max(t_top, t_bottom) - tolerance_mm
            hi = min(t_top, t_bottom) + tolerance_mm
            if hi >= lo:
                intervals.append((lo, hi))
        return merge_intervals(intervals)

    def feasible_knife_intervals(self, tolerance_mm: float) -> list[tuple[float, float]]:
        seams = self.seam_intervals(tolerance_mm)
        covered = self.coverage_intervals()
        image = ((-0.5 - self.hinge_x) / self.px_per_mm,
                 (self.source.frame.width - .5 - self.hinge_x) / self.px_per_mm)
        return intersect_intervals(intersect_intervals(seams, covered), [image])


def build_side(
    side: str,
    source: Original,
    calibration: dict | None,
    lens: Lens | dict | None,
    options: dict,
) -> SideGeometry:
    if calibration is None:
        raise InputError(f"Adopt a ruler on the {side} scan before making a shared proof.")
    try:
        scale = _float(calibration.get("px_per_mm"), f"{side} ruler scale", low=0.000001)
    except AttributeError as exc:
        raise InputError(f"Adopt a valid ruler on the {side} scan.") from exc
    if lens is None:
        raise InputError(f"Adopt or supply the lens direction/pitch on the {side} scan.")
    if not isinstance(lens, Lens):
        lens = Lens.read(lens)

    nested: dict[str, Any] = {}
    container_names = [side, "sides", "datums", "markers", "registration", "geometry", "references"]
    container_names += [
        f"{side}_marks", f"{side}_markers", f"{side}_datum", f"{side}_registration",
        f"{side}_reference", f"{side}_geometry",
    ]
    for container in container_names:
        value = options.get(container)
        if isinstance(value, dict):
            candidate = value.get(side) if side in ("front", "back") and isinstance(value.get(side), dict) else value
            if isinstance(candidate, dict):
                nested = {**nested, **candidate}
    flat = options

    prefixes = {
        "front": ("front_", "face_", "obverse_", ""),
        "back": ("back_", "reverse_", "verso_", "rear_", ""),
    }[side]

    def lookup(names: tuple[str, ...], default: Any = None) -> Any:
        for name in names:
            if name in nested and nested[name] is not None:
                return nested[name]
        for prefix in prefixes:
            for name in names:
                key = prefix + name
                if key in flat and flat[key] is not None:
                    return flat[key]
        return default

    hinge_value = lookup((
        "hinge", "hinge_point", "hinge_x", "hinge_x_px", "flip_edge", "flip_edge_point",
        "flip_edge_x", "flip_edge_x_px", "flip_x", "flip_x_px", "fold_edge", "fold",
        "fold_x", "spine_x", "spine", "edge_reference", "edge_point", "reference_edge",
        "register_edge", "datum_x", "datum", "anchor_x", "anchor", "edge_x", "edge", "x0",
        "flip", "flip_reference", "spine", "hinge_reference", "reference",
    ))
    top_value = lookup((
        "top", "top_point", "top_y", "top_y_px", "top_px", "common_top", "upper",
        "upper_point", "upper_y", "y_top", "y_top_px", "start_y", "y0",
    ))
    bottom_value = lookup((
        "bottom", "bottom_point", "bottom_y", "bottom_y_px", "bottom_px", "common_bottom",
        "lower", "lower_point", "lower_y", "y_bottom", "y_bottom_px", "end_y", "y1",
    ))
    field_hint = nested.get("field") if isinstance(nested.get("field"), dict) else options.get("field")
    if isinstance(field_hint, dict):
        if top_value is None and field_hint.get("y") is not None:
            top_value = field_hint["y"]
        if bottom_value is None and field_hint.get("y") is not None and field_hint.get("h") is not None:
            bottom_value = float(field_hint["y"]) + float(field_hint["h"]) - 1
        if hinge_value is None and field_hint.get("flip_x") is not None:
            hinge_value = field_hint["flip_x"]
    if hinge_value is None or top_value is None or bottom_value is None:
        raise InputError(
            f"Mark the {side} flip-edge reference and common top/bottom positions before planning."
        )
    hinge_x = _as_x(hinge_value, f"{side} flip-edge reference")
    top_y = _as_y(top_value, f"{side} common top")
    bottom_y = _as_y(bottom_value, f"{side} common bottom")
    w, h = source.frame.size
    if not (-1 <= hinge_x <= w and -1 <= top_y <= h and -1 <= bottom_y <= h):
        raise InputError(f"A {side} reference marker is outside its original.")
    if bottom_y <= top_y:
        raise InputError(f"The {side} common bottom must be below its top marker.")

    phase_value = lookup((
        "seam_phase", "seam_center_phase", "gap_phase", "seam_offset_phase", "phase",
    ))
    if phase_value is None:
        phase_value = options.get("seam_phase", 0.5)
    phase = _float(phase_value, f"{side} seam phase", low=-10, high=10) % 1.0

    seam_point_value = lookup((
        "seam_reference", "seam_center_point", "gap_reference", "first_seam_point", "seam_mark",
    ))
    seam_x_value = lookup(("seam_center_x", "first_seam_x", "seam_x", "gap_x"))
    if seam_point_value is not None:
        seam_x = _as_x(seam_point_value, f"{side} seam reference")
        seam_y = _as_y(seam_point_value, f"{side} seam reference")
        lens = Lens(lens.pitch, seam_x - lens.slope * seam_y - phase * lens.pitch, lens.slope)
    elif seam_x_value is not None:
        seam_x = _as_x(seam_x_value, f"{side} seam x")
        seam_y_value = lookup(("seam_y", "seam_reference_y"))
        seam_y = _as_y(seam_y_value, f"{side} seam y") if seam_y_value is not None else top_y
        lens = Lens(lens.pitch, seam_x - lens.slope * seam_y - phase * lens.pitch, lens.slope)

    return SideGeometry(side, source, scale, lens, hinge_x, top_y, bottom_y, phase)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class DuoCandidate:
    u_mm: float
    q_mm: float
    shift_mm: float
    crop_mm: float
    normalized_cost: float
    cost_mm: float
    priority: str

    def as_dict(self) -> dict:
        return {
            "front_left_mm": round(self.u_mm, 9),
            "back_left_datum_mm": round(self.q_mm, 9),
            "back_shift_mm": round(self.shift_mm, 9),
            "absolute_back_shift_mm": round(abs(self.shift_mm), 9),
            "front_cropped_pattern_mm": round(self.crop_mm, 9),
            "tradeoff_cost_mm": round(self.cost_mm, 9),
            "normalized_cost": round(self.normalized_cost, 9),
            "priority": self.priority,
        }


def _pattern_edges(front: SideGeometry, pattern: Rect | None) -> tuple[float, float, float]:
    if pattern is None:
        pattern = Rect(0, 0, front.source.frame.width, front.source.frame.height)
    left = (pattern.x - 0.5 - front.hinge_x) / front.px_per_mm
    right = (pattern.right - 0.5 - front.hinge_x) / front.px_per_mm
    return left, right, max(0.0, right - left)


def _crop_at(u: float, width: float, pl: float, pr: float) -> float:
    return max(0.0, u - pl) + max(0.0, pr - (u + width))


def _best_u_for_pattern(
    interval: tuple[float, float], width: float, pl: float, pr: float, pattern_width: float,
) -> tuple[tuple[float, float], float]:
    u0, u1 = interval
    target_lo = min(pl, pr - width)
    target_hi = max(pl, pr - width)
    overlap = intersect_intervals([interval], [(target_lo, target_hi)])
    floor_crop = max(0.0, pattern_width - width)
    if overlap:
        return overlap[0], floor_crop
    if u1 < target_lo:
        return (u1, u1), _crop_at(u1, width, pl, pr)
    return (u0, u0), _crop_at(u0, width, pl, pr)


def _candidate_for_pair(
    fi: tuple[float, float],
    qi: tuple[float, float],
    shift_bounds: tuple[float, float],
    width: float,
    pl: float,
    pr: float,
    pattern_width: float,
    shift_scale: float,
    crop_scale: float,
    priority: str,
    weights: tuple[float, float],
    home: float = 0.0,
) -> DuoCandidate | None:
    u0, u1 = fi
    q0, q1 = qi
    b0, b1 = shift_bounds
    w_shift, w_crop = weights

    def make(u: float, b: float, used_priority: str) -> DuoCandidate:
        q = b - u
        crop = _crop_at(u, width, pl, pr)
        norm = (
            w_shift * abs(b - home) / max(shift_scale, 1e-12)
            + w_crop * crop / max(crop_scale, 1e-12)
        ) / max(w_shift + w_crop, 1e-12)
        return DuoCandidate(u, q, b, crop, norm, abs(b - home) + crop, used_priority)

    if priority == "shift":
        raw = (u0 + q0, u1 + q1)
        common = intersect_intervals([(min(raw), max(raw))], [shift_bounds])
        if not common:
            return None
        b = project_interval(home, common[0])
        allowed_u = intersect_intervals([fi], [(b - q1, b - q0)])
        if not allowed_u:
            return None
        best_u, _ = _best_u_for_pattern(allowed_u[0], width, pl, pr, pattern_width)
        # Prefer the middle of the equally good u range for numerical safety.
        u = (best_u[0] + best_u[1]) / 2
        return make(u, b, priority)

    if priority == "pattern":
        best_u_range, _ = _best_u_for_pattern(fi, width, pl, pr, pattern_width)
        raw_b = (best_u_range[0] + q0, best_u_range[1] + q1)
        common = intersect_intervals([(min(raw_b), max(raw_b))], [shift_bounds])
        if not common:
            return None
        b = project_interval(home, common[0])
        allowed_u = intersect_intervals([best_u_range], [(b - q1, b - q0)])
        if not allowed_u:
            # Projection can land at a boundary; solve directly for an endpoint.
            candidates = [best_u_range[0], best_u_range[1]]
            feasible = [u for u in candidates if b - q1 - 1e-8 <= u <= b - q0 + 1e-8]
            if not feasible:
                return None
            u = feasible[0]
        else:
            u = (allowed_u[0][0] + allowed_u[0][1]) / 2
        return make(u, b, priority)

    # Balanced: the piecewise-linear objective can only change slope at these
    # coordinates, plus the original interval boundaries.
    critical = [
        u0, u1, pl, pr - width,
        -q0 + home, -q1 + home,
        b0 - q0, b0 - q1, b1 - q0, b1 - q1,
    ]
    critical.extend(np.linspace(u0, u1, 9).tolist())
    best: DuoCandidate | None = None
    for u_value in critical:
        u = project_interval(float(u_value), fi)
        b_interval = intersect_intervals([(u + q0, u + q1)], [shift_bounds])
        if not b_interval:
            continue
        b = project_interval(home, b_interval[0])
        candidate = make(u, b, "balanced")
        if best is None or (candidate.normalized_cost, candidate.cost_mm, abs(candidate.shift_mm)) < (
            best.normalized_cost, best.cost_mm, abs(best.shift_mm),
        ):
            best = candidate
    return best


def plan_geometry(
    front: SideGeometry,
    back: SideGeometry,
    *,
    width_mm: float,
    tolerance_mm: float,
    front_start_range_mm: tuple[float, float] | None,
    shift_bounds_mm: tuple[float, float],
    pattern: Rect | None,
    priority: str = "balanced",
    weights: tuple[float, float] = (1.0, 1.0),
    select: int | str | None = None,
    shift_home_mm: float = 0.0,
    explicit_u_mm: float | None = None,
    explicit_shift_mm: float | None = None,
) -> dict[str, Any]:
    front_left = front.feasible_knife_intervals(tolerance_mm)
    front_right_t = front.feasible_knife_intervals(tolerance_mm)
    back_left = back.feasible_knife_intervals(tolerance_mm)
    back_right_t = back.feasible_knife_intervals(tolerance_mm)

    # Right front board coordinate is u+W, so shift right-side t intervals by -W.
    front_pair = intersect_intervals(front_left, shift_intervals(front_right_t, -width_mm))
    if front_start_range_mm is not None:
        front_pair = intersect_intervals(front_pair, [front_start_range_mm])
    # Back right has mirrored t=q-W, hence q=t_right+W.
    back_pair = intersect_intervals(back_left, shift_intervals(back_right_t, width_mm))

    pl, pr, pattern_width = _pattern_edges(front, pattern)
    shift_scale = max(abs(shift_bounds_mm[0]), abs(shift_bounds_mm[1]), 1.0)
    crop_scale = max(pattern_width, 1.0)

    candidates: list[DuoCandidate] = []

    def add_u_candidate(u_value: float) -> None:
        if not union_contains(u_value, front_pair):
            return
        matched = best_shift_for_u(u_value, back_pair, shift_bounds_mm, shift_home_mm)
        if matched is None:
            return
        b_value, q_value = matched
        crop_value = _crop_at(u_value, width_mm, pl, pr)
        norm = (
            weights[0] * abs(b_value - shift_home_mm) / max(shift_scale, 1e-12)
            + weights[1] * crop_value / max(crop_scale, 1e-12)
        ) / max(sum(weights), 1e-12)
        candidates.append(DuoCandidate(
            u_value, q_value, b_value, crop_value, norm,
            abs(b_value - shift_home_mm) + crop_value, "candidate",
        ))

    critical_u = [
        pl, pr - width_mm,
        shift_bounds_mm[0] - 0.0, shift_bounds_mm[1],
    ]
    for lo, hi in front_pair:
        critical_u.extend((lo, hi, (lo + hi) / 2))
    for q0, q1 in back_pair:
        critical_u.extend((
            shift_home_mm - q0, shift_home_mm - q1,
            shift_bounds_mm[0] - q0, shift_bounds_mm[0] - q1,
            shift_bounds_mm[1] - q0, shift_bounds_mm[1] - q1,
        ))
    for (_, hi_left), (lo_right, _) in zip(back_pair, back_pair[1:]):
        critical_u.append(shift_home_mm - (hi_left + lo_right) / 2)
    for u_value in critical_u:
        if isfinite(u_value):
            add_u_candidate(float(u_value))

    # De-duplicate near-identical plans and retain the best representative.
    unique: list[DuoCandidate] = []
    for candidate in sorted(candidates, key=lambda c: (c.normalized_cost, c.cost_mm, abs(c.shift_mm), c.u_mm)):
        if any(
            abs(candidate.u_mm - old.u_mm) < 1e-7
            and abs(candidate.shift_mm - old.shift_mm) < 1e-7
            and candidate.priority == old.priority
            for old in unique
        ):
            continue
        unique.append(candidate)

    ranked = {
        "balanced": sorted(
            unique,
            key=lambda c: (c.normalized_cost, c.cost_mm, abs(c.shift_mm - shift_home_mm), c.u_mm),
        ),
        "pattern": sorted(
            unique,
            key=lambda c: (c.crop_mm, abs(c.shift_mm - shift_home_mm), c.u_mm),
        ),
        "shift": sorted(
            unique,
            key=lambda c: (abs(c.shift_mm - shift_home_mm), c.crop_mm, c.u_mm),
        ),
    }
    recommended_list = ranked.get(priority, ranked["balanced"])
    all_ranked = ranked["balanced"]

    diagnostics = {
        "front_left_feasible_intervals": len(front_left),
        "front_right_feasible_intervals": len(front_right_t),
        "front_shared_width_intervals": len(front_pair),
        "back_left_feasible_intervals": len(back_left),
        "back_right_feasible_intervals": len(back_right_t),
        "back_shared_width_intervals": len(back_pair),
        "candidate_count": len(all_ranked),
        "front_pair_ranges_mm": [list(map(lambda v: round(v, 6), item)) for item in front_pair[:40]],
        "back_pair_ranges_mm": [list(map(lambda v: round(v, 6), item)) for item in back_pair[:40]],
    }

    if not front_pair or not back_pair or not all_ranked:
        reasons: list[str] = []
        for label, geometry in (("front", front), ("back", back)):
            seam_only = geometry.seam_intervals(tolerance_mm)
            coverage_only = geometry.coverage_intervals()
            if not coverage_only:
                reasons.append(f"The {label} original scan has no complete top-to-bottom covered knife column.")
            elif seam_only and not intersect_intervals(seam_only, coverage_only):
                reasons.append(
                    f"The {label} scan misses original evidence on every seam-safe line; "
                    "a transparent/uncovered middle segment cannot be accepted from its endpoints."
                )
        if not front_left or not front_right_t:
            reasons.append("At least one front knife has no full-height seam-and-evidence interval.")
        elif not front_pair:
            reasons.append("The fixed finished width does not put both front knives in full-height safe intervals.")
        if front_start_range_mm is not None and not intersect_intervals(
            intersect_intervals(front_left, shift_intervals(front_right_t, -width_mm)),
            [front_start_range_mm],
        ):
            reasons.append("No front first-knife position lies in the supplied start range.")
        if not back_left or not back_right_t:
            reasons.append("At least one back knife has no full-height seam-and-evidence interval.")
        elif not back_pair:
            reasons.append("The fixed finished width does not put both mirrored back knives in safe intervals.")
        if front_pair and back_pair:
            required_shifts = []
            unrestricted_bounds = (-10_000.0, 10_000.0)
            for fi in front_pair:
                test_u = [fi[0], fi[1], (fi[0] + fi[1]) / 2]
                zero_u = home_sum_u(fi, back_pair, shift_home_mm)
                if zero_u is not None:
                    test_u.append(zero_u)
                for u_value in test_u:
                    matched = best_shift_for_u(u_value, back_pair, unrestricted_bounds, shift_home_mm)
                    if matched is not None:
                        required_shifts.append(abs(matched[0] - shift_home_mm))
            min_shift = min(required_shifts, default=10_000.0)
            reasons.append(
                f"Shared knives require about {min_shift:.4f} mm of back shift, outside the clamp limit."
            )
            diagnostics["minimum_required_back_shift_mm"] = round(min_shift, 6)
        return {"feasible": False, "reasons": reasons, "diagnostics": diagnostics}

    selected_index = 0
    selected = None
    explicit_error = None
    if explicit_u_mm is not None:
        u_value = float(explicit_u_mm)
        if not union_contains(u_value, front_pair):
            explicit_error = "The requested subpixel front knife position is not feasible for both front knives/evidence."
        elif explicit_shift_mm is not None:
            b_value = float(explicit_shift_mm)
            q_value = b_value - u_value
            if not (shift_bounds_mm[0] - 1e-8 <= b_value <= shift_bounds_mm[1] + 1e-8
                    and union_contains(q_value, back_pair)):
                explicit_error = "The requested back shift does not place both mirrored back knives on full-height evidence."
        else:
            matched = best_shift_for_u(u_value, back_pair, shift_bounds_mm, shift_home_mm)
            if matched is None:
                explicit_error = "The requested front position has no back shift inside the clamp limit."
            else:
                b_value, q_value = matched
        if explicit_error is None:
            crop_value = _crop_at(u_value, width_mm, pl, pr)
            norm = (
                weights[0] * abs(b_value - shift_home_mm) / max(shift_scale, 1e-12)
                + weights[1] * crop_value / max(crop_scale, 1e-12)
            ) / max(sum(weights), 1e-12)
            selected = DuoCandidate(
                u_value, q_value, b_value, crop_value, norm,
                abs(b_value - shift_home_mm) + crop_value, "explicit",
            )
            recommended_list = [selected] + recommended_list
            ranked[priority] = recommended_list
    if selected is None and explicit_error is not None:
        return {"feasible": False, "reasons": [explicit_error], "diagnostics": diagnostics}
    if selected is None:
        if isinstance(select, int) and not isinstance(select, bool):
            selected_index = max(0, min(select, len(recommended_list) - 1))
        elif isinstance(select, str) and select in ranked:
            priority = select
            recommended_list = ranked[priority]
        selected = recommended_list[selected_index] if recommended_list else all_ranked[0]

    return {
        "feasible": True,
        "selected": selected,
        "selected_index": selected_index,
        "priority": priority,
        "table": recommended_list,
        "ranked": ranked,
        "balanced": all_ranked,
        "diagnostics": diagnostics,
        "pattern_edges_mm": [round(pl, 7), round(pr, 7)],
        "pattern_width_mm": round(pattern_width, 7),
    }


# ---------------------------------------------------------------------------
# Row-by-row evidence
# ---------------------------------------------------------------------------

def line_evidence(side: SideGeometry, x_px: float, tolerance_mm: float) -> dict:
    source = side.source
    h, w = source.frame.height, source.frame.width
    y_first = int(floor(min(side.top_y, side.bottom_y) + 0.5))
    y_last = int(floor(max(side.top_y, side.bottom_y) + 0.5))
    errors: list[float] = []
    missing: list[int] = []
    outside: list[int] = []
    total = 0
    worst = 0.0
    worst_y = None
    for iy in range(y_first, y_last + 1):
        total += 1
        err = abs(side.seam_signed_error_mm(x_px, iy))
        errors.append(err)
        if err > worst:
            worst, worst_y = err, iy
        ix = int(floor(x_px + 0.5))
        if not (0 <= iy < h and 0 <= ix < w):
            outside.append(iy)
            continue
        if not bool(source.frame.valid[iy, ix]):
            missing.append(iy)
    seam_ok = worst <= tolerance_mm + 1e-9
    coverage_ok = not missing and not outside
    first_bad = (missing or outside or [None])[0]
    return {
        "source_id": source.id,
        "source_name": source.name,
        "x_px": round(x_px, 7),
        "max_seam_error_mm": round(worst, 8),
        "seam_tolerance_mm": tolerance_mm,
        "seam_ok": seam_ok,
        "coverage_ok": coverage_ok,
        "evidence_ok": seam_ok and coverage_ok,
        "rows_checked": total,
        "uncovered_rows": len(missing) + len(outside),
        "first_uncovered_y_px": first_bad,
        "worst_seam_y_px": worst_y,
    }


def _integer_product_rect(front: SideGeometry, left_x: float, right_x: float) -> Rect:
    x0 = max(0, int(floor(left_x + 0.5 + 0.5)))  # edge e=x-.5 => integer x=e+.5
    x1 = min(front.source.frame.width, int(ceil(right_x + 0.5 - 1e-9)) + 1)
    y0 = max(0, int(floor(front.top_y + 0.5)))
    y1 = min(front.source.frame.height, int(ceil(front.bottom_y - 0.5)) + 1)
    if x1 - x0 < 1:
        center = int(project_interval((left_x + right_x) / 2, (0, front.source.frame.width - 1)))
        x0, x1 = center, center + 1
    if y1 - y0 < 1:
        yc = int(project_interval((front.top_y + front.bottom_y) / 2,
                                  (0, front.source.frame.height - 1)))
        y0, y1 = yc, yc + 1
    x1 = max(x1, x0 + 1)
    y1 = max(y1, y0 + 1)
    if x1 > front.source.frame.width:
        x0, x1 = max(0, front.source.frame.width - 1), front.source.frame.width
    if y1 > front.source.frame.height:
        y0, y1 = max(0, front.source.frame.height - 1), front.source.frame.height
    return Rect(x0, y0, x1 - x0, y1 - y0)


def solve_reading(
    front: SideGeometry,
    back: SideGeometry,
    *,
    width_mm: float,
    tolerance_mm: float,
    front_start_range_mm: tuple[float, float] | None,
    shift_bounds_mm: tuple[float, float],
    pattern: Rect | None,
    options: dict,
) -> Reading:
    priority = str(_first(options, ("priority", "objective", "prefer", "selection_mode"), "balanced"))
    if priority not in ("balanced", "pattern", "shift"):
        priority = "balanced"
    w_shift = _float(options.get("back_shift_weight", 1.0), "back shift weight", low=0, high=100)
    w_crop = _float(options.get("front_crop_weight", options.get("crop_weight", 1.0)),
                    "front crop weight", low=0, high=100)
    if w_shift == 0 and w_crop == 0:
        w_shift = w_crop = 1.0
    select = options.get("candidate_index", options.get("select", options.get("candidate")))
    if isinstance(select, float) and select.is_integer():
        select = int(select)
    home = _float(_first(options, (
        "back_shift_home_mm", "home_back_shift_mm", "current_back_shift_mm",
        "back_shift_origin_mm", "fixture_home_mm",
    ), 0.0), "back shift home", low=-5000, high=5000)

    explicit_u = _first(options, (
        "selected_u_mm", "explicit_u_mm", "u_mm", "front_start_mm", "left_mm",
        "start_mm", "selected_start_mm",
    ))
    if explicit_u is None:
        explicit_x = _first(options, ("front_left_edge_px", "selected_front_x_px", "left_x_px"))
        if explicit_x is not None:
            explicit_u = front.x_to_t(_as_x(explicit_x, "explicit front left edge"))
    explicit_shift = _first(options, (
        "selected_back_shift_mm", "explicit_back_shift_mm", "back_shift_mm", "shift_mm",
    ))
    explicit_u = _float(explicit_u, "explicit knife position", low=-5000, high=5000) if explicit_u is not None else None
    explicit_shift = _float(explicit_shift, "explicit back shift", low=-5000, high=5000) if explicit_shift is not None else None
    planned = plan_geometry(
        front, back, width_mm=width_mm, tolerance_mm=tolerance_mm,
        front_start_range_mm=front_start_range_mm, shift_bounds_mm=shift_bounds_mm,
        pattern=pattern, priority=priority, weights=(w_shift, w_crop), select=select,
        shift_home_mm=home,
        explicit_u_mm=explicit_u,
        explicit_shift_mm=explicit_shift,
    )
    result = Reading("duo-press", "Back-to-back actual-size trim proof")
    result.include(front.source, back.source)
    result.scope = {"source_id": front.source.id, "back_source_id": back.source.id}

    if not planned["feasible"]:
        result.fields = {
            "feasible": False,
            "adoptable": False,
            "safe": False,
            "ok": False,
            "plan": None,
            "width_mm": width_mm,
            "seam_center_tolerance_mm": tolerance_mm,
            "reasons": planned["reasons"],
            **planned["diagnostics"],
        }
        result.hints.extend(planned["reasons"])
        result.hints.append("No adoption was created; relax a range/tolerance or rescan the missing full-height section.")
        return result

    chosen: DuoCandidate = planned["selected"]
    u_left = chosen.u_mm
    u_right = u_left + width_mm
    q_left = chosen.q_mm
    q_right = q_left - width_mm
    f_left_x = front.t_to_x(u_left)
    f_right_x = front.t_to_x(u_right)
    b_left_x = back.t_to_x(q_left)   # edge paired with front left / board left
    b_right_x = back.t_to_x(q_right) # edge paired with front right / board right
    back_scan_left = min(b_left_x, b_right_x)
    back_scan_right = max(b_left_x, b_right_x)

    evidence = {
        "front_left": line_evidence(front, f_left_x, tolerance_mm),
        "front_right": line_evidence(front, f_right_x, tolerance_mm),
        "back_edge_for_front_left": line_evidence(back, b_left_x, tolerance_mm),
        "back_edge_for_front_right": line_evidence(back, b_right_x, tolerance_mm),
    }
    feasible_evidence = all(item["evidence_ok"] for item in evidence.values())
    # Interval arithmetic is exact enough; dense evidence is a final guard.
    if not feasible_evidence:
        result.fields = {
            "feasible": False,
            "adoptable": False,
            "reason": "The selected interval failed row-by-row seam or original-scan evidence.",
            "evidence": evidence,
            **planned["diagnostics"],
        }
        result.hints.append("The candidate looked valid at interval level but failed complete row evidence.")
        return result

    height_mm = front.height_mm
    rect = _integer_product_rect(front, f_left_x, f_right_x)
    plan = {
        "schema": "angleproof-duo-trim-v1",
        "front_source_id": front.source.id,
        "back_source_id": back.source.id,
        "width_mm": width_mm,
        "height_mm": round(height_mm, 8),
        "front_px_per_mm": round(front.px_per_mm, 9),
        "back_px_per_mm": round(back.px_per_mm, 9),
        "seam_center_tolerance_mm": tolerance_mm,
        "seam_phase": front.seam_phase,
        "back_seam_phase": back.seam_phase,
        "back_shift_mm": round(chosen.shift_mm, 9),
        "back_shift_home_mm": round(home, 9),
        "front_hinge_x_px": front.hinge_x,
        "front_top_y_px": front.top_y,
        "front_bottom_y_px": front.bottom_y,
        "back_hinge_x_px": back.hinge_x,
        "back_top_y_px": back.top_y,
        "back_bottom_y_px": back.bottom_y,
        "front_left_edge_px": round(f_left_x, 9),
        "front_right_edge_px": round(f_right_x, 9),
        "back_edge_for_front_left_px": round(b_left_x, 9),
        "back_edge_for_front_right_px": round(b_right_x, 9),
        "back_left_edge_px": round(back_scan_left, 9),
        "back_right_edge_px": round(back_scan_right, 9),
        "board_left_mm": round(u_left, 9),
        "board_right_mm": round(u_right, 9),
        "integer_field": rect.as_dict(),
        "priority": priority,
        "evidence": evidence,
    }

    candidate_rows = []
    table_candidates = planned.get("table", planned["balanced"])
    for index, candidate in enumerate(table_candidates[:24]):
        row = candidate.as_dict()
        row["index"] = index
        row["selected"] = abs(candidate.u_mm - chosen.u_mm) < 1e-7 and abs(candidate.shift_mm - chosen.shift_mm) < 1e-7
        candidate_rows.append(row)

    best_pattern = planned["ranked"]["pattern"][0].as_dict() if planned["ranked"]["pattern"] else None
    best_shift = planned["ranked"]["shift"][0].as_dict() if planned["ranked"]["shift"] else None

    result.fields = {
        "feasible": True,
        "adoptable": True,
        "selected_index": next((row["index"] for row in candidate_rows if row["selected"]), 0),
        "priority": priority,
        "finished_width_mm": round(width_mm, 7),
        "common_height_mm_front": round(front.height_mm, 7),
        "common_height_mm_back": round(back.height_mm, 7),
        "height_disagreement_mm": round(abs(front.height_mm - back.height_mm), 7),
        "seam_center_tolerance_mm": tolerance_mm,
        "front_start_mm": round(u_left, 7),
        "front_finish_mm": round(u_right, 7),
        "back_shift_mm": round(chosen.shift_mm, 7),
        "back_shift_home_mm": round(home, 7),
        "minimum_back_movement_mm": round(abs(chosen.shift_mm - home), 7),
        "front_cropped_pattern_mm": round(chosen.crop_mm, 7),
        "balanced_cost": round(chosen.normalized_cost, 7),
        "front_left_edge_px": round(f_left_x, 9),
        "front_right_edge_px": round(f_right_x, 9),
        "back_left_edge_px": round(back_scan_left, 9),
        "back_right_edge_px": round(back_scan_right, 9),
        "back_edge_for_front_left_px": round(b_left_x, 9),
        "back_edge_for_front_right_px": round(b_right_x, 9),
        "evidence": evidence,
        "candidate_count": planned["diagnostics"]["candidate_count"],
        "safe": True,
        "ok": True,
        "plan": plan,
        "candidate": {**chosen.as_dict(), **{
            "front_left_edge_px": round(f_left_x, 7),
            "front_right_edge_px": round(f_right_x, 7),
            "back_left_edge_px": round(back_scan_left, 7),
            "back_right_edge_px": round(back_scan_right, 7),
        }},
        "options": candidate_rows,
        "plans": candidate_rows,
        "candidates": candidate_rows,
        "feasible_candidates": candidate_rows,
        "least_crop_plan": best_pattern,
        "least_shift_plan": best_shift,
        "knives": [
            {"board_edge": "left", "front_edge": "Left", "flipped_back_edge": "Right",
             "board_mm": round(u_left, 7), "front_x_px": round(f_left_x, 7),
             "back_x_px": round(b_left_x, 7)},
            {"board_edge": "right", "front_edge": "Right", "flipped_back_edge": "Left",
             "board_mm": round(u_right, 7), "front_x_px": round(f_right_x, 7),
             "back_x_px": round(b_right_x, 7)},
        ],
        "front_left_x_px": round(f_left_x, 7),
        "front_right_x_px": round(f_right_x, 7),
        "back_offset_mm": round(chosen.shift_mm, 7),
        "front_trim_mm": round(chosen.crop_mm, 7),
        "pattern_loss_mm": round(chosen.crop_mm, 7),
    }
    result.rows = [
        {"knife": "front-left", "face": "front", "edge": "Left",
         "scan_x_px": round(f_left_x, 6), "board_mm": round(u_left, 6), **evidence["front_left"]},
        {"knife": "front-right", "face": "front", "edge": "Right",
         "scan_x_px": round(f_right_x, 6), "board_mm": round(u_right, 6), **evidence["front_right"]},
        {"knife": "back-paired-front-left", "face": "back", "edge": "Right(after flip)",
         "scan_x_px": round(b_left_x, 6), "board_mm": round(u_left, 6),
         **evidence["back_edge_for_front_left"]},
        {"knife": "back-paired-front-right", "face": "back", "edge": "Left(after flip)",
         "scan_x_px": round(b_right_x, 6), "board_mm": round(u_right, 6),
         **evidence["back_edge_for_front_right"]},
    ]
    result.rows.extend(candidate_rows)
    result.marks = [
        outline(rect, "Adopted product pixels", "teal"),
        segment((f_left_x, front.top_y), (f_left_x, front.bottom_y), "L shared knife", "orange"),
        segment((f_right_x, front.top_y), (f_right_x, front.bottom_y), "R shared knife", "orange"),
    ]
    result.state = {
        "activate_source": front.source.id,
        "source_settings": {
            "source_id": front.source.id,
            "changes": {"field": {
                "source_id": front.source.id,
                "rect": rect.as_dict(),
                "duo_trim": plan,
            }},
        },
        "adopt": {"zones": {"duo_trim": plan}},
    }
    result.scope = {"source_id": front.source.id, "field": rect.as_dict(),
                    "back_source_id": back.source.id, "duo_trim": plan}
    result.hints.append("All row checks passed from common top to bottom; subpixel edge coordinates are retained in the adoption.")
    result.hints.append("Adopt this proof, then use Physical trim probe and click the front original.")

    # Native evidence image and an actual-size PDF are convenience artifacts.
    try:
        img = front.source.frame.rgba[rect.slices]
        result.files["front-product-evidence.png"] = to_png(img)
        result.files["duo-trim-plan.json"] = json.dumps(plan, ensure_ascii=False, indent=2).encode("utf-8")
        pdf = _duo_pdf(front, back, plan, options)
        if pdf is not None:
            result.files["back-to-back-proof.pdf"] = pdf
    except Exception:
        # Planning/reporting remains valid even if optional rendering input is odd.
        pass
    return result


def _duo_pdf(front: SideGeometry, back: SideGeometry, plan: dict, options: dict) -> bytes | None:
    paper_options = {key: options[key] for key in ("paper", "landscape", "margin") if key in options}
    sheet = Sheet.read(paper_options) if paper_options else Sheet(210.0, 297.0, 15.0, "A4")
    width = plan["width_mm"]
    height = plan["height_mm"]
    if width + 12 > sheet.usable_width or 2 * height + 70 > sheet.height - 2 * sheet.margin:
        return None
    front_rect = Rect(**plan["integer_field"])
    front_img = front.source.frame.rgba[front_rect.slices]
    back_rect = _integer_product_rect(back, plan["back_left_edge_px"], plan["back_right_edge_px"])
    back_img = back.source.frame.rgba[back_rect.slices][:, ::-1, :]

    x0 = (sheet.width - width) / 2
    y_top = sheet.margin + 24
    y_back_top = y_top + height + 22

    front_img_x = x0 - (plan["front_left_edge_px"] - (front_rect.x - .5)) / front.px_per_mm
    front_img_y = y_top - (front.top_y - (front_rect.y - .5)) / front.px_per_mm
    front_img_w = front_rect.w / front.px_per_mm
    front_img_h = front_rect.h / front.px_per_mm

    back_right_boundary = back_rect.right - .5
    back_img_x = x0 - (back_right_boundary - plan["back_edge_for_front_left_px"]) / back.px_per_mm
    back_img_y = y_back_top - (back.top_y - (back_rect.y - .5)) / back.px_per_mm
    back_img_w = back_rect.w / back.px_per_mm
    back_img_h = back_rect.h / back.px_per_mm

    def draw(pdf: Pdf, font: int) -> list[Page]:
        page = Page.start(pdf, sheet, font)
        page.text(sheet.margin, sheet.margin, "AngleProof / back-to-back shared knives", 11)
        page.text(sheet.margin, sheet.margin + 6,
                  f"{width:.3f} mm wide / shift back {plan['back_shift_mm']:.3f} mm / native scales", 8)
        page.image(front_img_x, front_img_y, front_img_w, front_img_h, front_img)
        page.line(x0, y_top, x0, y_top + height, .35, 0)
        page.line(x0 + width, y_top, x0 + width, y_top + height, .35, 0)
        page.text(x0, y_top - 4, "FRONT", 8)
        page.image(back_img_x, back_img_y, back_img_w, back_img_h, np.ascontiguousarray(back_img))
        page.line(x0, y_back_top, x0, y_back_top + height, .35, 0)
        page.line(x0 + width, y_back_top, x0 + width, y_back_top + height, .35, 0)
        page.text(x0, y_back_top - 4, "BACK (horizontally flipped)", 8)
        return [page]

    return _render_pages(sheet, draw)


# ---------------------------------------------------------------------------
# Point probe after adoption
# ---------------------------------------------------------------------------

def coverage_at_point(source: Original, x: float, y: float) -> dict:
    h, w = source.frame.height, source.frame.width
    inside_grid = -0.5 <= x <= w - 0.5 and -0.5 <= y <= h - 0.5
    ix = int(floor(x + 0.5))
    iy = int(floor(y + 0.5))
    pixel_in = 0 <= ix < w and 0 <= iy < h
    opaque = False
    rgba = None
    if pixel_in:
        values = source.frame.rgba[iy, ix].tolist()
        rgba = values
        opaque = values[3] == 255
    covered = bool(inside_grid and pixel_in and opaque)
    return {
        "source_id": source.id,
        "source_name": source.name,
        "x_px": round(x, 6),
        "y_px": round(y, 6),
        "pixel_px": [ix, iy] if pixel_in else None,
        "inside_original": inside_grid and pixel_in,
        "opaque": opaque,
        "covered_by_original_scan": covered,
        "RGBA": rgba,
    }


def probe_adopted(plan: dict, front_source: Original, back_source: Original, point: tuple[float, float]) -> Reading:
    x, y = point
    kf = _float(plan.get("front_px_per_mm", 0) or 0, "front scale", low=0) if plan.get("front_px_per_mm") else None
    # The stored plan deliberately keeps marker coordinates; recover scale from
    # edge separation when a scale was not embedded by an older caller.
    if kf is None:
        width_px = abs(plan["front_right_edge_px"] - plan["front_left_edge_px"])
        kf = width_px / _float(plan["width_mm"], "width", low=1e-9)
    kb = plan.get("back_px_per_mm")
    if not kb:
        back_width_px = abs(plan["back_edge_for_front_right_px"] - plan["back_edge_for_front_left_px"])
        kb = back_width_px / plan["width_mm"]
    u = (x - plan["front_hinge_x_px"]) / kf
    v = (y - plan["front_top_y_px"]) / kf
    xb = plan["back_hinge_x_px"] + kb * (plan["back_shift_mm"] - u)
    yb = plan["back_top_y_px"] + kb * v

    left = float(plan["board_left_mm"])
    right = float(plan["board_right_mm"])
    top = 0.0
    bottom = float(plan["height_mm"])
    inside = left - 1e-8 <= u <= right + 1e-8 and top - 1e-8 <= v <= bottom + 1e-8

    d_left = abs(u - left)
    d_right = abs(u - right)
    nearest = "left" if d_left <= d_right else "right"
    nearest_distance = min(d_left, d_right)
    flipped_edge = "Right" if nearest == "left" else "Left"
    flipped_edge_code = "back_right" if nearest == "left" else "back_left"
    front_edge_x = plan["front_left_edge_px"] if nearest == "left" else plan["front_right_edge_px"]
    back_edge_x = (plan["back_edge_for_front_left_px"] if nearest == "left"
                   else plan["back_edge_for_front_right_px"])

    front_cov = coverage_at_point(front_source, x, y)
    back_cov = coverage_at_point(back_source, xb, yb)
    issues = []
    messages = []
    if not inside:
        issues.append("point_outside_finished_product")
        messages.append("Point is outside the adopted finished width/height.")
    if not front_cov["covered_by_original_scan"]:
        issues.append("front_original_scan_missing_at_point")
        messages.append("Front original scan does not cover this point.")
    if not back_cov["covered_by_original_scan"]:
        issues.append("back_original_scan_missing_at_mapped_point")
        messages.append("Mapped back point is not covered by the back original scan.")
    alert = " ".join(messages) if messages else None

    rect = Rect(**plan["integer_field"]) if plan.get("integer_field") else None
    result = Reading("trim-probe", "Physical trim probe / back-to-back match")
    result.include(front_source, back_source)
    result.fields = {
        "duo_trim": True,
        "ok": not issues,
        "status": "ok" if not issues else issues[0],
        "inside_product": inside,
        "point_outside_product": not inside,
        "issues": issues,
        "messages": messages,
        "alert": alert,
        "location_px": [x, y],
        "board_location_mm": [round(u, 7), round(v, 7)],
        "back_location_px": [round(xb, 9), round(yb, 9)],
        "back_location_mm": [round(plan["back_shift_mm"] - u, 7), round(v, 7)],
        "closest_vertical_knife": nearest,
        "closest_cut_edge": ("Left" if nearest == "left" else "Right"),
        "distance_to_nearest_vertical_knife_mm": round(nearest_distance, 9),
        "distance_to_flipped_edge_mm": round(nearest_distance, 9),
        "flipped_knife_edge": flipped_edge,
        "flipped_knife_edge_code": flipped_edge_code,
        "flipped_back_edge": flipped_edge,
        "front_knife_edge_px": round(front_edge_x, 6),
        "matched_back_knife_edge_px": round(back_edge_x, 9),
        "after_flip_edge_x_px": round(back_edge_x, 9),
        "front_coverage": front_cov,
        "back_coverage": back_cov,
        "coverage": {"front": front_cov, "back": back_cov},
        "front_scan_covered": front_cov["covered_by_original_scan"],
        "back_scan_covered": back_cov["covered_by_original_scan"],
        "front_covered": front_cov["covered_by_original_scan"],
        "back_covered": back_cov["covered_by_original_scan"],
        "covered_by_original_scan": front_cov["covered_by_original_scan"] and back_cov["covered_by_original_scan"],
        "original_coverage_ok": front_cov["covered_by_original_scan"] and back_cov["covered_by_original_scan"],
        "outside_product": not inside,
        "nearest_knife": nearest,
        "nearest_knife_distance_mm": round(nearest_distance, 7),
        "distance_mm": round(nearest_distance, 7),
        "flipped_edge": flipped_edge,
        "after_flip_edge": flipped_edge,
        "back_point_px": [round(xb, 6), round(yb, 6)],
        "same_back_position_px": [round(xb, 6), round(yb, 6)],
        "millimeters_from_cut_origin": [round(d_left, 7), round(v, 7)],
    }
    result.rows = [
        {"face": "front", "edge": "Left", "distance_mm": round(d_left, 7),
         "edge_x_px": round(plan["front_left_edge_px"], 6), "covered": front_cov["covered_by_original_scan"]},
        {"face": "front", "edge": "Right", "distance_mm": round(d_right, 7),
         "edge_x_px": round(plan["front_right_edge_px"], 6), "covered": front_cov["covered_by_original_scan"]},
        {"face": "back", "edge": "Left(scan)", "distance_mm": round(abs((plan["back_shift_mm"] - u) -
                                                                       ((min(plan["back_edge_for_front_left_px"],
                                                                             plan["back_edge_for_front_right_px"])
                                                                         - plan["back_hinge_x_px"]) / kb)), 7),
         "edge_x_px": round(plan["back_left_edge_px"], 6), "covered": back_cov["covered_by_original_scan"]},
        {"face": "back", "edge": "Right(scan)", "distance_mm": round(abs((plan["back_shift_mm"] - u) -
                                                                        ((max(plan["back_edge_for_front_left_px"],
                                                                              plan["back_edge_for_front_right_px"])
                                                                          - plan["back_hinge_x_px"]) / kb)), 7),
         "edge_x_px": round(plan["back_right_edge_px"], 6), "covered": back_cov["covered_by_original_scan"]},
    ]
    result.marks = [dot(x, y, "Front probe", "orange")]
    if rect is not None:
        result.marks.insert(0, outline(rect, "Adopted product", "teal"))
    result.marks.extend([
        segment((plan["front_left_edge_px"], plan["front_top_y_px"]),
                (plan["front_left_edge_px"], plan["front_bottom_y_px"]), "L", "blue"),
        segment((plan["front_right_edge_px"], plan["front_top_y_px"]),
                (plan["front_right_edge_px"], plan["front_bottom_y_px"]), "R", "blue"),
        segment((x, y), (front_edge_x, y), f"{nearest_distance:.3f} mm", "orange"),
    ])
    result.scope = {"source_id": front_source.id, "point": [x, y], "duo_trim": plan}
    if issues:
        result.hints.append("Probe warning: " + (alert or ", ".join(issues)))
    result.hints.append(f"After the vertical flip, the nearest {nearest} front knife is the back {flipped_edge} edge.")
    return result
