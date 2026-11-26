"""Joint gray-scale assignment and one-per-photo tonal correction.

Several angle photographs of the same print can each show part of one physical
gray card.  The board keeps a single ordered standard scale.  For every
photograph the readable cells are assigned distinct standard levels while the
physical order is preserved (missing levels may be skipped and a standard level
may never be reused inside one photograph).  Each photograph gets exactly one
affine brightness correction whose residuals stay inside the operator tolerance.
A photograph only participates when it reaches the first photograph through a
chain of photographs sharing at least two actually measured standard levels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from .imaging import InputError, LUMA, Rect, number, outline, to_png
from .library import Original, Reading
from .light import StepReading, _chart, _sample

MAX_LEVELS = 14
MIN_LEVELS = 3
CANDIDATE_CAP = 100
ENUMERATION_NODES = 60_000
SEARCH_NODES = 250_000
_PALETTE = (
    (36, 90, 81), (203, 77, 58), (84, 107, 209), (224, 136, 48), (120, 74, 160),
    (31, 138, 170), (150, 104, 40), (94, 142, 62), (178, 62, 128), (70, 70, 70),
)


@dataclass(frozen=True, slots=True)
class Cell:
    """One physical gray-scale cell positioned on the reference plane."""

    index: int
    rectangle: Rect
    nominal: float
    reading: StepReading | None
    readable: bool
    status: str


@dataclass(frozen=True, slots=True)
class Assignment:
    """A feasible ordered mapping of physical cells to standard level indices."""

    pairs: tuple[tuple[int, int], ...]  # (cell index, standard level index)
    gain: float
    offset: float
    rms: float
    max_residual: float

    @property
    def levels(self) -> tuple[int, ...]:
        return tuple(level for _cell, level in self.pairs)


@dataclass(slots=True)
class PhotoCells:
    photo: Original
    cells: list[Cell]
    candidates: list[Assignment] = field(default_factory=list)
    exclusion: str = ""

    @property
    def readable(self) -> list[Cell]:
        return [cell for cell in self.cells if cell.readable]


def _fit(pairs: tuple[tuple[int, int], ...], observed: list[float], nominal: list[float]) -> Assignment:
    x = np.array([observed[cell] for cell, _level in pairs], dtype=np.float64)
    y = np.array([nominal[level] for _cell, level in pairs], dtype=np.float64)
    design = np.column_stack((x, np.ones_like(x)))
    gain, offset = np.linalg.lstsq(design, y, rcond=None)[0]
    predicted = gain * x + offset
    residual = predicted - y
    return Assignment(
        pairs, float(gain), float(offset),
        float(np.sqrt(np.mean(residual ** 2))), float(np.max(np.abs(residual))),
    )


def _enumerate(
    cells: list[Cell], nominal: list[float], tolerance: float,
) -> tuple[list[Assignment], bool]:
    """Feasible assignments for one physical gray card.

    The standard scale is one physical object: cell *k* is standard level *k*.
    A readable cell is therefore either retained at its own standard level or
    skipped (missing exposure, clipping, or a residual outside the tolerance).
    The retained levels keep their physical order, missing levels are skipped
    and a standard level can never be used twice in one photograph.
    """
    readable = [cell for cell in cells if cell.readable]
    observed = [0.0] * len(cells)
    for cell in readable:
        observed[cell.index] = cell.reading.luma
    found: list[Assignment] = []
    nodes = 0
    capped = False

    def walk(position: int, chosen: list[tuple[int, int]]) -> None:
        nonlocal nodes, capped
        nodes += 1
        if nodes > ENUMERATION_NODES or len(found) >= CANDIDATE_CAP * 4:
            capped = True
            return
        if position == len(readable):
            if len(chosen) >= 2:
                candidate = _fit(tuple(chosen), observed, nominal)
                if candidate.gain > 0 and candidate.max_residual <= tolerance:
                    found.append(candidate)
            return
        cell = readable[position]
        walk(position + 1, chosen)  # skip this readable cell
        walk(position + 1, [*chosen, (cell.index, cell.index)])  # retain at its standard level

    walk(0, [])
    found.sort(key=lambda item: (-len(item.pairs), item.rms))
    return found[:CANDIDATE_CAP], capped

def _connected(level_sets: list[set[int]], anchor: int = 0) -> set[int]:
    """Photographs reachable from the anchor through any chain member.

    A photograph joins when it shares at least two actually measured standard
    levels with any photograph already in the connected component, so evidence
    may be relayed through intermediate angle photographs. Photographs without
    retained levels can never be part of the chain.
    """
    if not level_sets[anchor]:
        return set()
    seen = {anchor}
    frontier = [anchor]
    while frontier:
        current = frontier.pop()
        for other in range(len(level_sets)):
            if other in seen or len(level_sets[other]) < 2:
                continue
            if len(level_sets[current] & level_sets[other]) >= 2:
                seen.add(other)
                frontier.append(other)
    return seen


def _movement(assignment: Assignment) -> float:
    return abs(assignment.gain - 1.0) + abs(assignment.offset)


def _dark_indices(nominal: list[float]) -> set[int]:
    middle = float(np.median(np.asarray(nominal)))
    return {index for index, value in enumerate(nominal) if value < middle}


@dataclass(slots=True)
class Scheme:
    choices: list[Assignment | None]  # one per photo, None when excluded
    participating: set[int]
    dark_score: tuple
    brightness_score: tuple


def _score(
    choices: list[Assignment | None], participating: set[int], nominal: list[float],
) -> tuple[tuple, tuple]:
    anchor = choices[0]
    anchor_levels = set(anchor.levels)
    other_levels: set[int] = set()
    retained_total = 0
    movement = 0.0
    rms_total = 0.0
    for index, assignment in enumerate(choices):
        if assignment is None or index not in participating:
            continue
        retained_total += len(assignment.pairs)
        movement += _movement(assignment)
        rms_total += assignment.rms
        if index != 0:
            other_levels.update(assignment.levels)
    dark = anchor_levels & _dark_indices(nominal)
    covered_dark = len(dark & other_levels)
    covered_all = len(anchor_levels & other_levels)
    # Lexicographic: keep the dark shared grays first, then every shared level,
    # then as many retained cells as possible, then move brightness least.
    dark_score = (covered_dark, covered_all, retained_total, -movement, -rms_total)
    # Lexicographic: smallest brightness movement, then most retained cells.
    brightness_score = (movement, -retained_total, rms_total)
    return dark_score, brightness_score


def _search(
    photo_sets: list[PhotoCells], nominal: list[float],
) -> tuple[Scheme | None, Scheme | None, bool]:
    anchor = photo_sets[0].candidates[0]
    level_sets: list[set[int]] = [set() for _ in photo_sets]
    level_sets[0] = set(anchor.levels)
    best_dark: Scheme | None = None
    best_bright: Scheme | None = None
    nodes = 0
    capped = False

    def walk(position: int, choices: list[Assignment | None]) -> None:
        nonlocal nodes, best_dark, best_bright, capped
        if nodes > SEARCH_NODES:
            capped = True
            return
        if position == len(photo_sets):
            nodes += 1
            participating = _connected(level_sets)
            if not participating:
                return
            dark_score, brightness_score = _score(choices, participating, nominal)
            if best_dark is None or dark_score > best_dark.dark_score:
                best_dark = Scheme(choices.copy(), set(participating), dark_score, brightness_score)
            if best_bright is None or brightness_score < best_bright.brightness_score:
                best_bright = Scheme(choices.copy(), set(participating), dark_score, brightness_score)
            return
        candidates = photo_sets[position].candidates
        if not candidates:
            choices.append(None)
            walk(position + 1, choices)
            choices.pop()
            return
        for candidate in candidates:
            choices.append(candidate)
            level_sets[position] = set(candidate.levels)
            walk(position + 1, choices)
            choices.pop()
            level_sets[position] = set()
            if capped:
                return

    walk(1, [anchor])
    return best_dark, best_bright, capped


def _read_cells(
    plane: Original, photo: Original, steps: list, nominal: list[float],
    min_support: float, max_clipping: float, overbright_margin: float,
) -> list[Cell]:
    brightest = max(nominal)
    cells = []
    for index, step in enumerate(steps):
        rectangle, level = step.rectangle, nominal[index]
        reading = _sample(plane, photo, rectangle)
        if reading is None:
            status = "no supported pixels"
            readable = False
        elif reading.coverage < min_support:
            status = "low support"
            readable = False
        elif reading.clipped > max_clipping:
            status = "clipped"
            readable = False
        elif reading.luma > brightest + overbright_margin:
            # Significantly brighter than the lightest standard level: the step
            # is overexposed and cannot be graded, so it is skipped.
            status = "above brightest standard level"
            readable = False
        else:
            status = "readable"
            readable = True
        cells.append(Cell(index, rectangle, level, reading, readable, status))
    return cells


def _anchor_assignment(
    cells: list[Cell], nominal: list[float], tolerance: float, minimum_levels: int,
) -> Assignment:
    if sum(cell.readable for cell in cells) < minimum_levels:
        raise InputError(
            f"The first photograph needs at least {minimum_levels} readable gray cells to define the scale."
        )
    enumerated, _capped = _enumerate(cells, nominal, tolerance)
    candidates = [item for item in enumerated if len(item.pairs) >= minimum_levels]
    if not candidates:
        raise InputError(
            "The first photograph has no assignment with enough gray cells inside the tolerance. "
            "Widen the fit tolerance, lower the minimum anchor levels, or check the chart field."
        )
    anchor = max(candidates, key=lambda item: (len(item.pairs), -item.rms))
    if anchor.gain <= 0:
        raise InputError("The first photograph does not show a monotone positive gray response.")
    return anchor

def _fit_diagram(photo_sets: list[PhotoCells], scheme: Scheme, nominal: list[float]) -> bytes:
    width, height = 720, 420
    left, top, right, bottom = 64, 28, width - 190, height - 48
    image = Image.new("RGB", (width, height), (250, 248, 241))
    draw = ImageDraw.Draw(image)
    draw.rectangle((left, top, right, bottom), outline=(120, 126, 118))
    for tick in range(6):
        value = tick / 5
        x = left + value * (right - left)
        y = bottom - value * (bottom - top)
        draw.line((x, top, x, bottom), fill=(226, 228, 218))
        draw.line((left, y, right, y), fill=(226, 228, 218))
        draw.text((x - 8, bottom + 8), f"{value:.1f}", fill=(86, 105, 98))
        draw.text((20, y - 6), f"{value:.1f}", fill=(86, 105, 98))
    draw.line((left, bottom, right, top), fill=(150, 154, 146), width=1)
    draw.text((width // 2 - 90, height - 18), "observed luma  →  nominal standard level", fill=(60, 72, 66))
    for photo_index, (photo_set, assignment) in enumerate(zip(photo_sets, scheme.choices, strict=True)):
        if assignment is None or photo_index not in scheme.participating:
            continue
        color = _PALETTE[photo_index % len(_PALETTE)]
        points = []
        for cell_index, level_index in assignment.pairs:
            cell = photo_set.cells[cell_index]
            x = left + cell.reading.luma * (right - left)
            y = bottom - nominal[level_index] * (bottom - top)
            points.append((x, y))
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        if len(points) >= 2:
            draw.line(points, fill=color, width=2)
        legend_y = top + 4 + photo_index * 18
        if legend_y >= bottom - 8:
            draw.text((right + 14, legend_y), f"+ {len(photo_sets) - photo_index} more", fill=(50, 58, 52))
            break
        draw.rectangle((right + 14, legend_y, right + 26, legend_y + 12), fill=color)
        draw.text((right + 32, legend_y), photo_set.photo.name[:22], fill=(50, 58, 52))
    draw.text((left, 8), "Joint gray-scale fit per participating photograph", fill=(36, 90, 81))
    return to_png(np.asarray(image, dtype=np.uint8))


def _scheme_summary(scheme: Scheme, photo_sets: list[PhotoCells]) -> dict:
    return {
        "participating_photographs": len(scheme.participating),
        "retained_cells": sum(
            len(scheme.choices[index].pairs) for index in scheme.participating
        ),
        "dark_priority": list(scheme.dark_score),
        "brightness_movement": round(scheme.brightness_score[0], 7),
    }


def build(
    plane: Original,
    photos: list[Original],
    chart: Rect,
    nominal_levels: list[float],
    direction: str,
    opts: dict,
) -> Reading:
    if len(photos) < 2:
        raise InputError("Select at least two angle photographs for a joint gray-scale chain.")
    if len(nominal_levels) != len(set(nominal_levels)) or not MIN_LEVELS <= len(nominal_levels) <= MAX_LEVELS:
        raise InputError(f"Give between {MIN_LEVELS} and {MAX_LEVELS} distinct nominal gray levels.")
    if direction not in {"across", "down"}:
        raise InputError("Read the gray chart across or down.")
    trim = number(opts.get("chart_trim", .16), "step inset", 0, .4)
    tolerance = number(opts.get("fit_tolerance", .05), "maximum fit residual", .002, .5)
    min_support = number(opts.get("min_step_support", .8), "minimum gray cell support", .1, 1)
    max_clipping = number(opts.get("max_clipping", .2), "maximum cell clipping", 0, .95)
    overbright_margin = number(
        opts.get("overbright_margin", .02), "overbright step margin", 0, .2,
    )
    minimum_anchor_levels = int(
        number(opts.get("minimum_anchor_levels", 3), "minimum first-photo levels", 2, len(nominal_levels)),
    )
    preference = opts.get("preference", "preserve_dark")
    if preference not in {"preserve_dark", "minimal_brightness"}:
        raise InputError("Choose a valid scheme preference.")
    steps = _chart(chart, direction, nominal_levels, trim)

    photo_sets: list[PhotoCells] = []
    for photo in photos:
        cells = _read_cells(
            plane, photo, steps, nominal_levels, min_support, max_clipping, overbright_margin,
        )
        photo_sets.append(PhotoCells(photo, cells))

    anchor = _anchor_assignment(
        photo_sets[0].cells, nominal_levels, tolerance, minimum_anchor_levels,
    )
    photo_sets[0].candidates = [anchor]
    enumeration_capped = False
    for photo_set in photo_sets[1:]:
        if len(photo_set.readable) < 2:
            photo_set.exclusion = "Fewer than two readable gray cells."
            continue
        photo_set.candidates, enumeration_capped = _enumerate(
            photo_set.cells, nominal_levels, tolerance,
        )
        if not photo_set.candidates:
            photo_set.exclusion = "No ordered level assignment fits inside the tolerance."

    dark_scheme, bright_scheme, search_capped = _search(photo_sets, nominal_levels)
    capped = enumeration_capped or search_capped
    if dark_scheme is None:
        raise InputError(
            "No chain reaches the first photograph with two or more shared measured gray levels. "
            "Widen the fit tolerance or check the chart field and clipping limits."
        )
    selected = dark_scheme if preference == "preserve_dark" else bright_scheme
    alternative = bright_scheme if preference == "preserve_dark" else dark_scheme

    result = Reading("gray-chain", "Joint gray-scale chain")
    result.include(plane, *photos)
    result.marks = [outline(chart, "Standard gray scale")]
    for cell in photo_sets[0].cells:
        tone = "teal" if cell.readable else "orange"
        result.marks.append(outline(cell.rectangle, str(cell.index + 1), tone))

    photo_records = []
    excluded = []
    for index, (photo_set, assignment) in enumerate(zip(photo_sets, selected.choices, strict=True)):
        if assignment is None or index not in selected.participating:
            reason = photo_set.exclusion or "No chain of two or more shared levels reaches the first photograph."
            excluded.append({"source_id": photo_set.photo.id, "photo": photo_set.photo.name, "reason": reason})
            continue
        retained = dict(assignment.pairs)
        observed_map = {
            str(level + 1): round(photo_set.cells[cell].reading.luma, 7)
            for cell, level in assignment.pairs
        }
        record = {
            "source_id": photo_set.photo.id,
            "photo": photo_set.photo.name,
            "angle_deg": photo_set.photo.angle,
            "retained_levels": [level + 1 for _cell, level in assignment.pairs],
            "observed_luma": observed_map,
            "gain": round(assignment.gain, 8),
            "offset": round(assignment.offset, 8),
            "rms_residual": round(assignment.rms, 7),
            "max_residual": round(assignment.max_residual, 7),
            "brightness_movement": round(_movement(assignment), 7),
        }
        photo_records.append(record)
        for cell in photo_set.cells:
            level = retained.get(cell.index)
            if cell.reading is None:
                luma = rgb = spread = coverage = clipping = None
            else:
                luma = round(cell.reading.luma, 7)
                rgb = [round(cell.reading.red, 7), round(cell.reading.green, 7), round(cell.reading.blue, 7)]
                spread = round(cell.reading.spread, 7)
                coverage = round(cell.reading.coverage, 6)
                clipping = round(cell.reading.clipped, 6)
            residual = None
            if level is not None:
                corrected = assignment.gain * cell.reading.luma + assignment.offset
                residual = round(corrected - nominal_levels[level], 7)
            result.rows.append({
                "photo": photo_set.photo.name,
                "angle_deg": photo_set.photo.angle,
                "cell": cell.index + 1,
                "assigned_level": None if level is None else level + 1,
                "status": "retained" if level is not None else ("skipped" if cell.readable else cell.status),
                "luma": luma,
                "RGB": rgb,
                "luma_p90_minus_p10": spread,
                "coverage": coverage,
                "clipping": clipping,
                "fit_residual": residual,
            })

    record = {
        "plane_id": plane.id,
        "chart": chart.as_dict(),
        "direction": direction,
        "levels": nominal_levels,
        "fit_tolerance": tolerance,
        "min_step_support": min_support,
        "max_clipping": max_clipping,
        "overbright_margin": overbright_margin,
        "minimum_anchor_levels": minimum_anchor_levels,
        "preference": preference,
        "photos": photo_records,
        "excluded": excluded,
    }
    result.fields = {
        "anchor_photograph": photos[0].name,
        "standard_levels": nominal_levels,
        "direction": direction,
        "fit_tolerance": tolerance,
        "preference": preference,
        "participating_photographs": len(selected.participating),
        "excluded_photographs": excluded,
        "search_capped": capped,
        "selected_scheme": _scheme_summary(selected, photo_sets),
        "other_preference_scheme": _scheme_summary(alternative, photo_sets),
        "photo_fits": photo_records,
    }
    result.files["gray-chain-fit.png"] = _fit_diagram(photo_sets, selected, nominal_levels)
    result.scope = {"source_id": plane.id, "chart": chart.as_dict()}
    result.state = {"adopt": {"grayscale": record}}
    result.hints.append(
        "One ordered standard scale is used board-wide. Every retained cell keeps the physical level order, "
        "missing levels are skipped and no level is reused inside one photograph."
    )
    result.hints.append(
        "Each participating photograph uses a single affine brightness correction whose largest cell residual "
        "stays inside the tolerance, and reaches the first photograph through two or more shared measured levels."
    )
    if excluded:
        result.hints.append("Excluded photographs are listed with the reason they could not join the chain.")
    if capped:
        result.hints.append("The assignment search reached its safety budget; the best feasible schemes are shown.")
    return result


def photo_entry(record: dict, source_id: str) -> dict | None:
    """Return the adopted correction entry for one participating photograph."""
    for entry in record.get("photos", []):
        if entry["source_id"] == source_id:
            return entry
    return None


def apply_correction(rgb01: np.ndarray, entry: dict) -> np.ndarray:
    """Apply the one affine luma correction while preserving chroma direction."""
    luma = rgb01 @ LUMA
    corrected = entry["gain"] * luma + entry["offset"]
    factor = np.where(luma > 1e-6, corrected / np.maximum(luma, 1e-6), 1.0)
    return np.clip(rgb01 * factor[:, :, None], 0.0, 1.0)


def common_range_mask(
    luma_a: np.ndarray, luma_b: np.ndarray, entry_a: dict, entry_b: dict, levels: list[float],
) -> tuple[np.ndarray, list[int]]:
    """Pixels whose corrected luma is bracketed in both photos by the same shared levels."""
    shared = sorted(set(entry_a["retained_levels"]) & set(entry_b["retained_levels"]))
    nominal = np.array([levels[level - 1] for level in shared], dtype=np.float64)
    mask = np.zeros(luma_a.shape, dtype=bool)
    if len(shared) < 2:
        return mask, shared
    corrected_a = entry_a["gain"] * luma_a + entry_a["offset"]
    corrected_b = entry_b["gain"] * luma_b + entry_b["offset"]
    index_a = np.searchsorted(nominal, corrected_a, side="right") - 1
    index_b = np.searchsorted(nominal, corrected_b, side="right") - 1
    inside = (index_a >= 0) & (index_a < len(nominal) - 1)
    inside &= (index_b >= 0) & (index_b < len(nominal) - 1)
    return inside & (index_a == index_b), shared
