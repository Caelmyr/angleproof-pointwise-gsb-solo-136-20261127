"""Supplementary-angle ("reshoot") planning and bracketed fine-text verification.

The operator circles fine-text blocks on the reference plane and gives every
block an observation angle that needs corroboration.  A block is only backed by
evidence when *two real originals* flank that angle, are no farther apart than a
set angular span and both contain enough countable native pixels (blown-white
pixels excluded).

Planning separates three kinds of evidence strictly:

* real photographs already imported (measured from their original pixels);
* detent stops that have been chosen but not shot yet (only "expected" witnesses);
* stops that were not chosen at all.

After the missing photographs are imported, :func:`verify_blocks` re-measures
everything against real originals only.  A whole photograph can have adequate
global exposure/coverage while a mapped text frame is still half outside the
frame; that block stays ``pending`` / 待补.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import isfinite

import numpy as np

from .geometry import aligned
from .imaging import InputError, Rect, integer, number, rect as parse_rect
from .library import Original, Reading

ANGLE_LIMIT = 90.0
ANGLE_EPS = 1e-7
MAX_STOPS = 31
MAX_TARGETS = 24
MAX_SHOT_LIMIT = 12
MAX_EXACT_SUBSETS = 220_000

STATUS_ZH = {
    "confirmed": "已补齐·已确认",
    "expected": "可望补齐",
    "pending": "待补",
    "impossible": "无法补齐",
    "deferred": "待安排",
}


# --------------------------------------------------------------------------- #
# Request parsing
# --------------------------------------------------------------------------- #

def _first_key(data: dict, *names: str):
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    return None


def _optional_number(data: dict, names: tuple[str, ...], default: float | None,
                     label: str, low: float, high: float) -> float | None:
    value = _first_key(data, *names)
    if value is None or value == "":
        return default
    return number(value, label, low, high)


@dataclass(frozen=True, slots=True)
class Block:
    key: str
    label: str
    angle: float
    rect: Rect

    def as_dict(self) -> dict:
        return {"key": self.key, "label": self.label, "angle": self.angle,
                "rect": self.rect.as_dict()}


@dataclass(frozen=True, slots=True)
class PlanConfig:
    max_pair_span: float
    min_pixels: int
    white_level: float
    frame_coverage: float
    current_angle: float
    stops: tuple[float, ...]
    shot_limit: int
    minimum_complete: int | None
    objective: str

    def as_dict(self) -> dict:
        return {
            "max_pair_span_deg": self.max_pair_span,
            "minimum_text_pixels": self.min_pixels,
            "white_level": self.white_level,
            "minimum_frame_coverage": self.frame_coverage,
            "current_angle": self.current_angle,
            "stops": list(self.stops),
            "shot_limit": self.shot_limit,
            "minimum_complete": self.minimum_complete,
            "objective": self.objective,
        }


def _parse_block_entry(entry: object, index: int, plane: Original) -> Block:
    key = f"t{index + 1}"
    default_label = f"Fine text {index + 1}"
    if isinstance(entry, str):
        text = entry.strip()
        label = default_label
        if "#" in text:
            text, label_text = text.split("#", 1)
            label = " ".join(label_text.split()) or default_label
        parts = [part for part in text.replace(";", ",").split(",")]
        nums = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            try:
                nums.append(float(part))
            except ValueError:
                label = part or label
        if len(nums) < 5:
            raise InputError(
                f"Text block {index + 1} needs x, y, w, h and an angle "
                "(x, y, w, h, angle [# label]).")
        x, y, w, h, angle = nums[:5]
        raw = {"x": x, "y": y, "w": w, "h": h}
        block_rect = parse_rect(raw, plane.frame.width, plane.frame.height,
                                f"text block {index + 1}", minimum=2)
        angle = number(angle, f"text block {index + 1} angle", -ANGLE_LIMIT, ANGLE_LIMIT)
        return Block(key, label, round(angle, 4), block_rect)

    if isinstance(entry, (list, tuple)):
        if len(entry) == 5 and all(isinstance(v, (int, float)) for v in entry):
            x, y, w, h, angle = entry
            entry = {"rect": {"x": x, "y": y, "w": w, "h": h}, "angle": angle}
        elif len(entry) == 4 and all(isinstance(v, (int, float)) for v in entry):
            x, y, w, h = entry
            entry = {"rect": {"x": x, "y": y, "w": w, "h": h}}
        else:
            raise InputError(f"Text block {index + 1} coordinate list is malformed.")

    if not isinstance(entry, dict):
        raise InputError("Every circled text block must be an object or a coordinate line.")

    raw_rect = _first_key(entry, "rect", "box", "bounds", "frame")
    if raw_rect is None:
        raw_rect = {name: entry.get(name) for name in ("x", "y", "w", "h", "width", "height")}
        if raw_rect.get("w") is None:
            raw_rect["w"] = raw_rect.get("width")
        if raw_rect.get("h") is None:
            raw_rect["h"] = raw_rect.get("height")
    if isinstance(raw_rect, (list, tuple)) and len(raw_rect) == 4:
        raw_rect = dict(zip(("x", "y", "w", "h"), raw_rect))
    block_rect = parse_rect(raw_rect, plane.frame.width, plane.frame.height,
                            f"text block {index + 1}", minimum=2)

    angle = _first_key(entry, "angle", "angle_deg", "target_angle", "observation_angle",
                       "view_angle", "needed_angle", "desired_angle")
    angle = number(angle if angle is not None else 0.0,
                   f"text block {index + 1} observation angle", -ANGLE_LIMIT, ANGLE_LIMIT)

    label = _first_key(entry, "label", "name", "text", "title")
    label = " ".join(str(label).split())[:80] if label not in (None, "") else default_label
    explicit_key = _first_key(entry, "key", "id")
    if isinstance(explicit_key, str) and explicit_key.strip():
        key = explicit_key.strip()[:40]
    return Block(key, label, round(float(angle), 4), block_rect)


def read_blocks(data: dict, plane: Original) -> list[Block]:
    raw = _first_key(data, *_TARGET_KEYS)
    if isinstance(raw, dict):
        raw = raw.get("targets") or raw.get("blocks") or raw.get("items")
    if raw is None:
        rects = _first_key(data, "rects", "boxes", "text_rects")
        angles = _first_key(data, "angles", "angle_degrees", "target_angles",
                            "observation_angles")
        if isinstance(rects, list) and rects:
            raw = []
            common_angle = angles if isinstance(angles, (int, float)) else None
            for index, rect_value in enumerate(rects):
                item = dict(rect_value) if isinstance(rect_value, dict) else list(rect_value)
                if isinstance(item, list) and len(item) == 4:
                    item = {"rect": dict(zip(("x", "y", "w", "h"), item))}
                if isinstance(item, dict):
                    if common_angle is not None:
                        item.setdefault("angle", common_angle)
                    elif isinstance(angles, list) and index < len(angles):
                        item.setdefault("angle", angles[index])
                raw.append(item)
    if isinstance(raw, str):
        raw = [line for line in raw.splitlines() if line.strip()]
    entries = list(raw) if isinstance(raw, list) else None
    if not entries:
        raise InputError("Circle at least one fine-text block with its observation angle.")
    if not 1 <= len(entries) <= MAX_TARGETS:
        raise InputError(f"Mark between 1 and {MAX_TARGETS} text blocks.")
    blocks = [_parse_block_entry(entry, i, plane) for i, entry in enumerate(entries)]
    keys = [block.key for block in blocks]
    if len(set(keys)) != len(keys):
        raise InputError("Every text block needs a distinct key.")
    return blocks


def _parse_stops(data: dict) -> tuple[float, ...]:
    raw = _first_key(data, "stops", "stop_angles", "detents", "detent_angles",
                     "available_angles", "stop_positions", "detent_positions",
                     "available_stops", "positions")
    if raw is None:
        return ()
    stops: list[float] = []
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        count = integer(raw, "stop count", 2, MAX_STOPS)
        low = _optional_number(data, ("stop_min", "first_stop", "min_angle"),
                              -24.0, "first stop", -ANGLE_LIMIT, ANGLE_LIMIT)
        high = _optional_number(data, ("stop_max", "last_stop", "max_angle"),
                                24.0, "last stop", -ANGLE_LIMIT, ANGLE_LIMIT)
        if high <= low:
            raise InputError("The last stop must be at a larger angle than the first.")
        stops = list(np.linspace(low, high, count))
    elif isinstance(raw, str):
        for token in raw.replace(";", ",").split(","):
            token = token.strip()
            if token:
                stops.append(number(token, "stop angle", -ANGLE_LIMIT, ANGLE_LIMIT))
    elif isinstance(raw, list):
        if not 1 <= len(raw) <= MAX_STOPS:
            raise InputError(f"Provide between 1 and {MAX_STOPS} stop angles.")
        stops = [number(value, "stop angle", -ANGLE_LIMIT, ANGLE_LIMIT) for value in raw]
    else:
        raise InputError("Provide the rig's available stop angles as a list.")
    return tuple(sorted({round(float(value), 4) for value in stops}))


def read_config(data: dict) -> PlanConfig:
    max_span = _optional_number(
        data, ("max_pair_span_deg", "max_span_deg", "pair_span_limit",
               "max_angle_gap", "max_separation_deg", "maximum_pair_span",
               "max_bracket_span", "max_degrees_between_photos", "pair_span_deg"),
        12.0, "maximum degrees between the bracketing pair", 0.5, 170.0)
    min_pixels_value = _first_key(data, "minimum_text_pixels", "min_text_pixels",
                                  "minimum_original_pixels", "min_original_pixels",
                                  "min_pixels", "required_pixels", "minimum_pixels",
                                  "minimum_pixel_count", "pixel_minimum", "min_count")
    if min_pixels_value is None or min_pixels_value == "":
        min_pixels = 300
    else:
        min_pixels = integer(min_pixels_value, "minimum countable original pixels",
                             1, 4_000_000)
    white_level = _optional_number(
        data, ("white_level", "white_ceiling", "blown_white_level", "white_threshold"),
        0.98, "blown-white level", 0.5, 1.0)
    frame_coverage = _optional_number(
        data, ("minimum_frame_coverage", "frame_coverage_floor", "min_frame_coverage",
               "completeness"),
        0.9, "minimum framed fraction", 0.5, 1.0)
    current_angle = _optional_number(
        data, ("current_angle", "rig_angle", "start_angle", "current_station",
               "current", "rig_position"),
        0.0, "rig current angle", -ANGLE_LIMIT, ANGLE_LIMIT)
    shot_limit_value = _first_key(data, "shot_limit", "max_shots", "shots_remaining",
                                  "budget", "shot_budget", "maximum_shots")
    shot_limit = MAX_SHOT_LIMIT if shot_limit_value is None else integer(
        shot_limit_value, "shot limit", 0, MAX_SHOT_LIMIT)
    minimum_value = _first_key(data, "minimum_complete", "min_complete",
                               "minimum_targets", "min_blocks", "minimum_blocks")
    minimum_complete = None if minimum_value in (None, "") else integer(
        minimum_value, "minimum blocks to complete", 1, MAX_TARGETS)
    objective = str(_first_key(data, "objective", "priority") or "maximize").strip().lower()
    if objective not in ("maximize", "movement", "minimum-movement", "coverage"):
        objective = "maximize"
    if objective in ("movement", "minimum-movement") and minimum_complete is None:
        minimum_complete = 1
    stops = _parse_stops(data)
    return PlanConfig(
        max_pair_span=float(max_span), min_pixels=min_pixels,
        white_level=float(white_level), frame_coverage=float(frame_coverage),
        current_angle=round(float(current_angle), 4), stops=stops,
        shot_limit=shot_limit, minimum_complete=minimum_complete,
        objective="movement" if objective in ("movement", "minimum-movement") else "maximize",
    )


# --------------------------------------------------------------------------- #
# Pixel / framing measurement in one real original
# --------------------------------------------------------------------------- #

def _r4(value: float | None) -> float | None:
    return None if value is None else round(float(value), 4)


def measure_witness(plane: Original, photo: Original, block: Block,
                    config: PlanConfig) -> dict:
    """Measure how much of *block* is really present and countable in *photo*."""
    rect = block.rect
    reasons: list[str] = []

    # Forward plane-grid sampling gives geometric/alpha coverage of the frame.
    rgb, valid = aligned(photo.frame, photo.placement, rect)
    valid &= plane.frame.valid[rect.slices]
    supported = int(valid.sum())
    coverage = supported / max(1, rect.area)

    # Count NATIVE original-photo pixels whose inverse registration lands in
    # the circled frame, excluding transparent and blown-white pixels.
    native_total = eligible = white_pixels = 0
    mapped_bounds = None
    try:
        placement = photo.placement
        inv = placement.invert()
        h, w = photo.frame.height, photo.frame.width
        corners_x = np.array([rect.x, rect.right, rect.right, rect.x], dtype=float)
        corners_y = np.array([rect.y, rect.y, rect.bottom, rect.bottom], dtype=float)
        qx, qy, qgood = placement.xy(corners_x, corners_y)
        if bool(qgood.all()) and all(isfinite(float(v)) for v in list(qx) + list(qy)):
            x0 = max(0, int(np.floor(qx.min())))
            x1 = min(w - 1, int(np.ceil(qx.max())))
            y0 = max(0, int(np.floor(qy.min())))
            y1 = min(h - 1, int(np.ceil(qy.max())))
            mapped_bounds = Rect(x0, y0, max(0, x1 - x0 + 1),
                                 max(0, y1 - y0 + 1)).as_dict()
            if x1 >= x0 and y1 >= y0:
                us = np.arange(x0, x1 + 1, dtype=float)
                vs = np.arange(y0, y1 + 1, dtype=float)
                uu, vv = np.meshgrid(us, vs)
                px, py, good = inv.xy(uu, vv)
                inside = good & (px >= rect.x - 0.5) & (px <= rect.right - 0.5)
                inside &= (py >= rect.y - 0.5) & (py <= rect.bottom - 0.5)
                alpha = photo.frame.valid[vv.astype(np.intp), uu.astype(np.intp)]
                present = inside & alpha
                native_total = int(present.sum())
                native_rgb = photo.frame.rgb[vv.astype(np.intp),
                                             uu.astype(np.intp), :3]
                blown = present & (native_rgb.min(axis=2) >= config.white_level * 255.0)
                white_pixels = int(blown.sum())
                eligible = int((present & ~blown).sum())
    except (InputError, ValueError, np.linalg.LinAlgError):
        # Degenerate placement: fall back to the aligned plane-grid count.
        native_total = supported
        grid_white = valid & (rgb.min(axis=2) >= config.white_level * 255.0)
        white_pixels = int(grid_white.sum())
        eligible = supported - white_pixels

    frame_complete = coverage + ANGLE_EPS >= config.frame_coverage
    half_captured = 0.2 <= coverage <= 0.75
    if not frame_complete:
        reasons.append("frame_partial")
    if eligible < config.min_pixels:
        reasons.append("too_few_pixels")
    if coverage > 0 and white_pixels / max(1, native_total) >= 0.5:
        reasons.append("mostly_blown_white")

    qualifies = not reasons
    return {
        "real": True,
        "expected": False,
        "source_id": photo.id,
        "name": photo.name,
        "angle_deg": _r4(photo.angle if photo.angle is not None else 0.0),
        "placement_kind": photo.metadata.get("placement", {}).get("kind", "identity")
        if photo.metadata.get("placement") else "identity",
        "eligible_pixels": int(eligible),
        "native_frame_pixels": int(native_total),
        "supported_pixels": supported,
        "white_pixels": int(white_pixels),
        "frame_area": int(rect.area),
        "frame_coverage": _r4(coverage),
        "frame_complete": bool(frame_complete),
        "half_captured": bool(half_captured and not frame_complete),
        "mapped_bounds": mapped_bounds,
        "qualifies": bool(qualifies),
        "reasons": reasons,
    }


def expected_witness(angle: float) -> dict:
    return {
        "real": False, "expected": True, "source_id": None,
        "name": f"Planned stop {angle:g}°", "angle_deg": _r4(angle),
        "eligible_pixels": None, "frame_coverage": None,
        "frame_complete": None, "half_captured": False,
        "qualifies": True, "reasons": [],
    }


# --------------------------------------------------------------------------- #
# Bracket selection
# --------------------------------------------------------------------------- #

def _side(witness: dict, theta: float) -> str | None:
    angle = float(witness["angle_deg"])
    if angle < theta - ANGLE_EPS:
        return "lower"
    if angle > theta + ANGLE_EPS:
        return "upper"
    return None


def find_bracket(witnesses: list[dict], theta: float, max_span: float,
                 *, require_qualifying: bool = True) -> dict | None:
    """Pick the best flanking pair whose angular span is within ``max_span``."""
    pool = [w for w in witnesses if (w.get("qualifies") or not require_qualifying)]
    lower = [w for w in pool if _side(w, theta) == "lower"]
    upper = [w for w in pool if _side(w, theta) == "upper"]
    best = None
    for lo in lower:
        for hi in upper:
            span = float(hi["angle_deg"]) - float(lo["angle_deg"])
            if span > max_span + ANGLE_EPS or span < -ANGLE_EPS:
                continue
            planned = int(not lo.get("real", True)) + int(not hi.get("real", True))
            min_pixels = min(
                (w.get("eligible_pixels") for w in (lo, hi)
                 if w.get("eligible_pixels") is not None),
                default=10**12)
            score = (planned, round(span, 6), -int(min_pixels),
                     str(lo.get("source_id") or ""), str(hi.get("source_id") or ""))
            if best is None or score < best[0]:
                best = (score, lo, hi, span, planned)
    if best is None:
        return None
    _, lo, hi, span, planned = best
    return {
        "before": lo, "after": hi, "span_deg": _r4(span),
        "planned_sides": planned, "real": planned == 0,
    }


def best_effort_sides(witnesses: list[dict], theta: float) -> dict:
    """Keep the closest disqualified candidate on each side for diagnostics."""
    output = {}
    for side in ("lower", "upper"):
        choices = [w for w in witnesses if _side(w, theta) == side]
        if not choices:
            output[side] = None
            continue
        if side == "lower":
            chosen = max(choices, key=lambda w: float(w["angle_deg"]))
        else:
            chosen = min(choices, key=lambda w: float(w["angle_deg"]))
        output[side] = chosen
    return output


def bracket_row(block: Block, bracket: dict | None) -> dict:
    row = {
        "key": block.key, "label": block.label, "angle_deg": block.angle,
        "rect": block.rect.as_dict(),
    }
    if not bracket:
        row.update({
            "before_source_id": None, "after_source_id": None,
            "before_angle": None, "after_angle": None, "span_deg": None,
        })
        return row
    before, after = bracket["before"], bracket["after"]
    row.update({
        "before_source_id": before.get("source_id"),
        "after_source_id": after.get("source_id"),
        "before_name": before.get("name"),
        "after_name": after.get("name"),
        "before_angle": before.get("angle_deg"),
        "after_angle": after.get("angle_deg"),
        "span_deg": bracket["span_deg"],
        "planned_sides": bracket["planned_sides"],
    })
    return row


# --------------------------------------------------------------------------- #
# Travel / ordering
# --------------------------------------------------------------------------- #

def travel_order(current: float, angles: list[float]) -> tuple[list[float], float]:
    """Minimum-total-angle route visiting every chosen stop, ending anywhere."""
    chosen = sorted(set(round(float(a), 4) for a in angles))
    if not chosen:
        return [], 0.0
    if len(chosen) == 1:
        return chosen, round(abs(chosen[0] - current), 4)
    lo, hi = chosen[0], chosen[-1]
    via_lo = abs(current - lo) + (hi - lo)
    via_hi = abs(current - hi) + (hi - lo)
    if via_lo <= via_hi:
        ordered = sorted(chosen)  # nearest low extreme first, sweep upward
        cost = via_lo
    else:
        ordered = sorted(chosen, reverse=True)
        cost = via_hi
    return ordered, round(cost, 4)


def order_steps(current: float, chosen: list[float],
                serves: dict[float, list[str]]) -> list[dict]:
    ordered, _ = travel_order(current, chosen)
    steps = []
    position = current
    cumulative = 0.0
    for index, angle in enumerate(ordered, 1):
        move = round(abs(angle - position), 4)
        cumulative = round(cumulative + move, 4)
        steps.append({
            "step": index, "angle": angle, "move_deg": move,
            "cumulative_deg": cumulative,
            "at_current": abs(angle - current) <= ANGLE_EPS,
            "serves": serves.get(angle, []),
        })
        position = angle
    return steps


# --------------------------------------------------------------------------- #
# Core evaluation
# --------------------------------------------------------------------------- #

_TARGET_KEYS = ("targets", "blocks", "text_blocks", "fine_texts", "texts",
                "text_regions", "word_boxes", "words", "regions", "marks", "frames")


def has_targets(data: dict) -> bool:
    value = _first_key(data, *_TARGET_KEYS)
    if value is not None:
        return True
    nested = _first_key(data, "reshoot_plan", "reshoot", "plan")
    return isinstance(nested, dict) and _first_key(nested, *_TARGET_KEYS) is not None


def unwrap_plan(data: dict) -> dict:
    """Merge a nested ``plan``/``reshoot_plan`` object's keys under the request."""
    nested_key = None
    nested = None
    for key in ("reshoot_plan", "plan", "reshoot"):
        if isinstance(data.get(key), dict):
            nested_key, nested = key, data[key]
            break
    if nested is not None:
        top = {k: v for k, v in data.items() if k != nested_key}
        return {**nested, **top}
    return data


def photo_pool(bench, plane: Original, data: dict) -> list[Original]:
    """Tolerantly collect angle photographs (does not 400 on one unplaced photo)."""
    chosen = data.get("photos")
    board = bench.board
    if chosen is None:
        ids = [s["id"] for s in board["sources"] if s["role"] == "photo"]
    else:
        ids = chosen if isinstance(chosen, list) else [chosen]
    photos: list[Original] = []
    plane_binding = plane.id
    for identity in ids:
        if not isinstance(identity, str):
            continue
        try:
            photo = bench.original(identity)
        except InputError:
            continue
        if photo.role != "photo":
            continue
        binding = (photo.metadata.get("placement") or {}).get("plane_id")
        if binding and binding != plane_binding:
            continue
        photos.append(photo)
    # De-duplicate while preserving stable order.
    seen = set()
    unique = []
    for photo in photos:
        if photo.id in seen:
            continue
        seen.add(photo.id)
        unique.append(photo)
    return unique[:48]


def evaluate(plane: Original, photos: list[Original], blocks: list[Block],
             config: PlanConfig) -> dict:
    """Measure real witnesses and search detent subsets for the best shoot plan."""
    # Real witness measurements per block.
    real_witnesses: dict[str, list[dict]] = {}
    for block in blocks:
        witnesses = [measure_witness(plane, photo, block, config) for photo in photos]
        real_witnesses[block.key] = witnesses

    current_brackets: dict[str, dict | None] = {}
    confirmed_keys: set[str] = set()
    for block in blocks:
        bracket = find_bracket(real_witnesses[block.key], block.angle,
                               config.max_pair_span)
        current_brackets[block.key] = bracket
        if bracket and bracket["real"]:
            confirmed_keys.add(block.key)

    # Candidate angles the operator can newly shoot at: every detent plus the
    # angle the rig is already stopped at.
    candidate_angles = sorted(set(config.stops) | {config.current_angle})

    def gained_by(chosen: tuple[float, ...]) -> dict[str, dict]:
        planned = [expected_witness(a) for a in chosen]
        result = {}
        for block in blocks:
            if block.key in confirmed_keys:
                continue
            bracket = find_bracket(
                real_witnesses[block.key] + planned, block.angle, config.max_pair_span)
            if bracket is not None:
                result[block.key] = bracket
        return result

    # Classify geometric possibility using every detent.
    all_stop_witnesses = [expected_witness(a) for a in candidate_angles]
    feasible_all: set[str] = set()
    for block in blocks:
        if block.key in confirmed_keys:
            continue
        if find_bracket(real_witnesses[block.key] + all_stop_witnesses,
                        block.angle, config.max_pair_span) is not None:
            feasible_all.add(block.key)

    # Enumerate subsets up to the shot budget (exact for the small rig).
    budget = min(config.shot_limit, len(candidate_angles))
    subsets: list[tuple[float, ...]] = [()]
    total_combos = sum(_binom(len(candidate_angles), r) for r in range(1, budget + 1))
    exact = total_combos <= MAX_EXACT_SUBSETS
    if exact:
        for r in range(1, budget + 1):
            subsets.extend(comb for comb in combinations(candidate_angles, r))
    else:
        # Large instance fallback: empty, singles and greedy growth.
        greedy = list(_greedy_subsets(candidate_angles, budget, gained_by))
        subsets.extend(greedy)

    best_key = None
    best_chosen: tuple[float, ...] = ()
    best_movement = 0.0
    best_count = 0
    best_gained: dict[str, dict] = {}
    max_gain_seen = 0

    def score_for(count: int, movement: float, size: int):
        if config.minimum_complete is not None or config.objective == "movement":
            target_min = config.minimum_complete or 1
            if count < target_min:
                # Infeasible threshold: maximise coverage, then minimise travel.
                return (1, -count, movement, size)
            # Threshold met: minimise movement, then shots, then cover more.
            return (0, movement, size, -count)
        # Default: maximise newly completed blocks, then minimise travel/shots.
        return (-count, movement, size)

    for chosen in subsets:
        gained = gained_by(chosen)
        count = len(gained)
        max_gain_seen = max(max_gain_seen, count)
        movement = travel_order(config.current_angle, list(chosen))[1]
        size = len(chosen)
        key = score_for(count, movement, size)
        if best_key is None or key < best_key or (
                key == best_key and tuple(chosen) < tuple(best_chosen)):
            best_key = key
            best_chosen = tuple(chosen)
            best_movement = movement
            best_count = count
            best_gained = gained

    chosen_angles = list(best_chosen)
    movement = best_movement
    gained_count = best_count

    # Threshold feasibility reporting.
    minimum_requested = config.minimum_complete
    if minimum_requested is None:
        threshold_reachable = True
    else:
        threshold_reachable = max_gain_seen >= minimum_requested

    # Recompute display brackets with the chosen set and build serves map.
    chosen_planned = [expected_witness(a) for a in chosen_angles]
    serves: dict[float, list[str]] = {a: [] for a in chosen_angles}
    target_reports = []
    for block in blocks:
        real = real_witnesses[block.key]
        current = current_brackets[block.key]
        planned_bracket = find_bracket(
            real + chosen_planned, block.angle, config.max_pair_span)
        sides = best_effort_sides(real, block.angle)
        if block.key in confirmed_keys:
            status = "confirmed"
            bracket = current
        elif planned_bracket is not None and block.key in best_gained:
            status = "expected"
            bracket = planned_bracket
            for witness in (planned_bracket["before"], planned_bracket["after"]):
                if not witness.get("real", True):
                    serves.setdefault(float(witness["angle_deg"]), []).append(block.key)
        elif block.key in feasible_all:
            status = "deferred"
            bracket = planned_bracket
        else:
            status = "impossible"
            bracket = None
        report = _target_report(block, status, bracket, current, sides, real, config)
        target_reports.append(report)

    steps = order_steps(config.current_angle, chosen_angles, serves)
    confirmed_count = len(confirmed_keys)
    expected_count = sum(1 for t in target_reports if t["status"] == "expected")
    summary = {
        "targets": len(blocks),
        "already_confirmed": confirmed_count,
        "newly_completed": expected_count,
        "cleared_after_shooting": confirmed_count + expected_count,
        "deferred": sum(1 for t in target_reports if t["status"] == "deferred"),
        "impossible": sum(1 for t in target_reports if t["status"] == "impossible"),
        "planned_shots": len(chosen_angles),
        "shot_limit": config.shot_limit,
        "movement_deg": movement,
        "current_angle": config.current_angle,
        "minimum_complete": minimum_requested,
        "minimum_reachable": bool(threshold_reachable),
        "exact_search": bool(exact),
    }
    order = {
        "sequence_angles": [step["angle"] for step in steps],
        "steps": steps,
        "movement_deg": movement,
        "start_angle": config.current_angle,
    }
    return {
        "summary": summary, "order": order, "targets": target_reports,
        "config": config.as_dict(),
    }


def _binom(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    value = 1
    for i in range(1, k + 1):
        value = value * (n - k + i) // i
    return value


def _all_subsets(angles: list[float], budget: int):
    yield ()
    for r in range(1, budget + 1):
        yield from combinations(angles, r)


def _greedy_subsets(angles: list[float], budget: int, gained_by):
    chosen: tuple[float, ...] = ()
    for _ in range(budget):
        candidates = []
        current_gain = len(gained_by(chosen))
        for angle in angles:
            if angle in chosen:
                continue
            trial = tuple(sorted(chosen + (angle,)))
            gain = len(gained_by(trial)) - current_gain
            movement = travel_order(0.0, list(trial))[1]
            candidates.append((-gain, movement, angle, trial))
        if not candidates:
            break
        _, _, _, trial = min(candidates)
        chosen = trial
        yield chosen


def _witness_brief(w: dict | None) -> dict | None:
    if w is None:
        return None
    eligible = w.get("eligible_pixels")
    return {
        "source_id": w.get("source_id"), "id": w.get("source_id"),
        "original_id": w.get("source_id"),
        "name": w.get("name"),
        "angle_deg": w.get("angle_deg"), "angle": w.get("angle_deg"),
        "real": w.get("real", True),
        "expected": w.get("expected", False),
        "qualifies": w.get("qualifies"),
        "eligible_pixels": eligible,
        "original_pixels": eligible,
        "counted_pixels": eligible,
        "pixel_count": eligible,
        "frame_coverage": w.get("frame_coverage"),
        "coverage": w.get("frame_coverage"),
        "half_captured": w.get("half_captured"),
        "reasons": w.get("reasons", []),
    }


def _target_report(block: Block, status: str, bracket: dict | None,
                    current: dict | None, sides: dict, witnesses: list[dict],
                    config: PlanConfig) -> dict:
    row = bracket_row(block, bracket)
    row["status"] = status
    row["status_zh"] = STATUS_ZH.get(status, status)
    row["confirmed"] = status == "confirmed"
    row["satisfied"] = status == "confirmed"
    row["complete"] = status == "confirmed"
    row["pending"] = status == "pending"
    row["needs_reshoot"] = status in ("pending", "deferred", "impossible")
    row["currently_confirmed"] = bool(current and current["real"])
    row["current_bracket"] = {
        "before_source_id": (current or {}).get("before", {}).get("source_id") if current else None,
        "after_source_id": (current or {}).get("after", {}).get("source_id") if current else None,
        "span_deg": current["span_deg"] if current else None,
    }
    row["before"] = _witness_brief((bracket or {}).get("before"))
    row["after"] = _witness_brief((bracket or {}).get("after"))
    row["lower_candidate"] = _witness_brief(sides.get("lower"))
    row["upper_candidate"] = _witness_brief(sides.get("upper"))
    # Full measured witnesses are useful to the metadata table / tests.
    row["witnesses"] = [_witness_brief(w) for w in witnesses]
    blockers = []
    for side in ("lower", "upper"):
        candidate = sides.get(side)
        if candidate is None:
            blockers.append(f"no_{side}_photo")
        elif not candidate.get("qualifies"):
            blockers.extend(f"{side}:{reason}" for reason in candidate.get("reasons", []))
    if status == "pending":
        row["blockers"] = sorted(set(blockers)) or ["no_qualifying_bracket"]
    else:
        row["blockers"] = sorted(set(blockers))
    return row


# --------------------------------------------------------------------------- #
# Post-import verification (real originals only)
# --------------------------------------------------------------------------- #

def verify_blocks(plane: Original, photos: list[Original], blocks: list[Block],
                  config: PlanConfig) -> dict:
    targets = []
    confirmed = 0
    for block in blocks:
        witnesses = [measure_witness(plane, photo, block, config) for photo in photos]
        bracket = find_bracket(witnesses, block.angle, config.max_pair_span)
        sides = best_effort_sides(witnesses, block.angle)
        if bracket and bracket["real"]:
            status = "confirmed"
            confirmed += 1
        else:
            status = "pending"  # 待补, including the half-frame-on-one-side case
        report = _target_report(block, status, bracket, bracket, sides, witnesses, config)
        if status == "pending" and not report["blockers"]:
            report["blockers"] = ["no_qualifying_bracket"]
        targets.append(report)
    summary = {
        "mode": "verify",
        "targets": len(blocks),
        "total": len(blocks),
        "confirmed": confirmed,
        "complete": confirmed,
        "confirmed_count": confirmed,
        "ok_count": confirmed,
        "pending": len(blocks) - confirmed,
        "pending_count": len(blocks) - confirmed,
        "pending_blocks": len(blocks) - confirmed,
        "needs_reshoot": len(blocks) - confirmed > 0,
        "pending_zh": STATUS_ZH["pending"],
        "shot_originals": len(photos),
    }
    return {"summary": summary, "targets": targets, "config": config.as_dict()}


# --------------------------------------------------------------------------- #
# Reading builders
# --------------------------------------------------------------------------- #

def _block_marks(report: dict) -> list[dict]:
    tone = "teal" if report["status"] == "confirmed" else (
        "orange" if report["status"] in ("pending", "expected") else "blue")
    rect = report["rect"]
    label = f'{report["key"]} {report["status_zh"]} {report["angle_deg"]:g}°'
    return [{"kind": "rect", **rect, "label": label, "tone": tone}]


def plan_reading(plane: Original, photos: list[Original], data: dict) -> Reading:
    config = read_config(data)
    blocks = read_blocks(data, plane)
    if not config.stops and "current_angle" not in data:
        raise InputError("Provide the rig's available stop positions and current angle.")
    evaluation = evaluate(plane, photos, blocks, config)
    result = Reading("reshoot-plan", "Supplementary shot order for fine-text evidence")
    result.include(plane, *photos)
    result.fields = {
        **evaluation["summary"],
        "config": config.as_dict(),
        "order": evaluation["order"],
        "schedule": evaluation["order"]["steps"],
        "shooting_order": evaluation["order"]["steps"],
        "shots": evaluation["order"]["sequence_angles"],
        "sequence_angles": evaluation["order"]["sequence_angles"],
        "movement_deg": evaluation["order"]["movement_deg"],
        "targets": evaluation["targets"],
        "blocks": evaluation["targets"],
        "plan": evaluation,
    }
    result.rows = [_flat_row(target) for target in evaluation["targets"]]
    result.marks = [mark for target in evaluation["targets"] for mark in _block_marks(target)]
    result.scope = {"source_id": plane.id, "kind": "reshoot-plan",
                    "targets": [b.as_dict() for b in blocks]}
    result.hints = _plan_hints(evaluation)
    result.state = {"reshoot_plan": {"config": config.as_dict(),
                                     "targets": [b.as_dict() for b in blocks]}}
    return result


def check_reading(plane: Original, photos: list[Original], data: dict,
                  *, kind: str = "reshoot-check", title: str | None = None) -> Reading:
    config = read_config(data)
    blocks = read_blocks(data, plane)
    verification = verify_blocks(plane, photos, blocks, config)
    result = Reading(kind, title or "Bracketed fine-text re-check")
    result.include(plane, *photos)
    result.fields = {
        **verification["summary"],
        "config": config.as_dict(),
        "targets": verification["targets"],
        "reshoot": verification,
    }
    result.rows = [_flat_row(target) for target in verification["targets"]]
    result.marks = [mark for target in verification["targets"] for mark in _block_marks(target)]
    result.scope = {"source_id": plane.id, "kind": "reshoot-check",
                    "targets": [b.as_dict() for b in blocks]}
    pending = verification["summary"]["pending"]
    if pending:
        result.hints.append(
            f"{pending} text block(s) remain 待补: a real flanking pair within "
            f"{config.max_pair_span:g}° with at least {config.min_pixels} countable "
            "original pixels is still missing. A half-framed side does not count.")
    else:
        result.hints.append("Every circled text block has two usable real flanking originals.")
    return result


def attach_to_sweep(report: Reading, plane: Original, photos: list[Original],
                    data: dict) -> dict | None:
    """Add plan-based bracket re-check to the existing capture quality sweep."""
    if not has_targets(data):
        return None
    config = read_config(data)
    blocks = read_blocks(data, plane)
    verification = verify_blocks(plane, photos, blocks, config)
    report.fields["reshoot"] = verification
    report.fields["reshoot_summary"] = verification["summary"]
    for target in verification["targets"]:
        row = _flat_row(target)
        row["row_kind"] = "text-block-bracket"
        report.rows.append(row)
    report.marks.extend(
        mark for target in verification["targets"] for mark in _block_marks(target))
    pending = verification["summary"]["pending"]
    report.fields["reshoot_pending"] = pending
    report.fields["reshoot_confirmed"] = verification["summary"]["confirmed"]
    if pending:
        report.hints.append(
            f"Plan re-check: {pending} fine-text block(s) still 待补 even if whole-"
            "photo exposure and coverage pass; inspect each frame's two sides.")
    return verification


def _flat_row(target: dict) -> dict:
    """Stable, table-friendly target row (nested details stay in fields)."""
    keys = ("key", "label", "angle_deg", "status", "status_zh",
            "before_source_id", "before_name", "before_angle",
            "after_source_id", "after_name", "after_angle", "span_deg",
            "currently_confirmed", "blockers")
    row = {key: target.get(key) for key in keys}
    before = target.get("before") or {}
    after = target.get("after") or {}
    row["before_eligible_pixels"] = before.get("eligible_pixels")
    row["after_eligible_pixels"] = after.get("eligible_pixels")
    row["before_frame_coverage"] = before.get("frame_coverage")
    row["after_frame_coverage"] = after.get("frame_coverage")
    return row


def _plan_hints(evaluation: dict) -> list[str]:
    summary = evaluation["summary"]
    hints = []
    if summary["already_confirmed"]:
        hints.append(
            f"{summary['already_confirmed']} block(s) already have two real flanking "
            "originals and need no new shot.")
    if summary["planned_shots"]:
        seq = " → ".join(f"{a:g}°" for a in evaluation["order"]["sequence_angles"])
        hints.append(
            f"Shoot in this order: {seq}. Planned stops are only 可望补齐 until imported "
            "and re-checked against real pixels.")
    else:
        hints.append("No additional stop can improve the brackets within the shot limit.")
    if summary["minimum_complete"] is not None and not summary["minimum_reachable"]:
        hints.append(
            f"The requested minimum of {summary['minimum_complete']} newly completed "
            "block(s) is not reachable with these stops and shot limit; showing the "
            "best effort instead.")
    return hints
