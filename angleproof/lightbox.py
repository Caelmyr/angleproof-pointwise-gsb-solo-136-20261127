"""Lightbox window sheets and relight verification on flat control grids."""

from __future__ import annotations

import numpy as np

from .imaging import InputError, Rect, gray_png, outline
from .library import Library, Original, Reading

GRID = 5
ALARM_LIMIT = 8.0
MIN_SIDE = 3


def _regions(width: int, height: int) -> list[list[Rect]]:
    xs = np.linspace(0, width, GRID + 1).astype(int)
    ys = np.linspace(0, height, GRID + 1).astype(int)
    return [
        [Rect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))
         for x1, x2 in zip(xs, xs[1:])]
        for y1, y2 in zip(ys, ys[1:])
    ]


def _cell_code(luma: np.ndarray, support: np.ndarray, cell: Rect, min_support: float):
    present = support[cell.slices]
    clean = luma[cell.slices][present]
    fraction = len(clean) / cell.area
    if fraction < min_support:
        return round(fraction, 6), None
    return round(fraction, 6), round(float(np.median(clean)) * 255.0, 4)


def window_sheet(source: Original, area: Rect, min_support: float) -> Reading:
    frame = source.frame.field(area)
    if min(frame.size) < GRID * 4:
        raise InputError("Mark a larger area for the 5 × 5 grid.")
    luma = frame.luminance()
    support = frame.valid
    grid = _regions(frame.width, frame.height)
    result = Reading("lightbox-window", "Lightbox window sheet")
    result.include(source)
    result.marks = [outline(area, "Grid field")]
    preview = np.zeros((area.h, area.w), dtype=np.float32)
    preview_support = np.zeros((area.h, area.w), dtype=bool)
    cells: dict[tuple[int, int], dict] = {}
    codes: dict[tuple[int, int], float] = {}
    for r in range(GRID):
        for c in range(GRID):
            local = grid[r][c]
            fraction, code = _cell_code(luma, support, local, min_support)
            in_frame = Rect(area.x + local.x, area.y + local.y, local.w, local.h)
            position = (r, c)
            cells[position] = {
                "cell": r * GRID + c + 1, "row": r + 1, "column": c + 1,
                "field": in_frame.as_dict(), "fraction": fraction, "brightness_code": code,
            }
            if code is not None:
                codes[position] = code
                preview[local.slices] = code / 255.0
                preview_support[local.slices] = support[local.slices]
            result.marks.append(outline(in_frame, str(r * GRID + c + 1),
                                        "teal" if code is not None else "orange"))
    spans = [(a, b) for a in range(GRID) for b in range(a + MIN_SIDE, GRID + 1)]
    candidates = []
    for top, bottom in spans:
        for left, right in spans:
            positions = [(r, c) for r in range(top, bottom) for c in range(left, right)]
            if any(position not in codes for position in positions):
                continue
            values = [codes[position] for position in positions]
            center = int(np.floor(np.mean(values) + 0.5))
            worst = max(abs(value - center) for value in values)
            # More cells first, then the largest alarm margin, then top-leftmost.
            candidates.append((len(positions), worst, top, left, bottom, right, center))
    if not candidates:
        raise InputError(
            "No rectangle of at least 3 × 3 cells has a reading in every cell. "
            "Mark a larger field or lower the minimum coverage."
        )
    candidates.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    count, worst, top, left, bottom, right, center = candidates[0]
    feasible = [item for item in candidates if item[1] <= ALARM_LIMIT]
    feasible.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    best_feasible = feasible[0] if feasible else None
    first = grid[top][left]
    last = grid[bottom - 1][right - 1]
    window_rect = Rect(
        area.x + first.x, area.y + first.y,
        last.right - first.x, last.bottom - first.y,
    )
    window = {
        "row_start": top + 1, "row_end": bottom, "column_start": left + 1, "column_end": right,
        "rows": bottom - top, "columns": right - left, "cell_count": count,
    }
    feasible_window = None
    if best_feasible is not None:
        f_count, f_worst, f_top, f_left, f_bottom, f_right, f_center = best_feasible
        feasible_window = {
            "row_start": f_top + 1, "row_end": f_bottom,
            "column_start": f_left + 1, "column_end": f_right,
            "rows": f_bottom - f_top, "columns": f_right - f_left,
            "cell_count": f_count, "center_code": f_center,
            "maximum_window_deviation": round(f_worst, 4),
            "tightest_margin_codes": round(ALARM_LIMIT - f_worst, 4),
        }
    for position, record in cells.items():
        r, c = position
        record["in_window"] = top <= r < bottom and left <= c < right
        result.rows.append(record)
        if record["in_window"]:
            result.marks.append(outline(Rect(**record["field"]), "", "blue"))
    result.marks.append(outline(window_rect, "Window", "blue"))
    result.fields = {
        "field": area.as_dict(),
        "grid": GRID,
        "minimum_coverage": min_support,
        "supported_cells": len(codes),
        "window": window,
        "window_bounds": window_rect.as_dict(),
        "center_code": center,
        "code_tolerance": int(ALARM_LIMIT),
        "window_meets_alarm_limit": worst <= ALARM_LIMIT,
        "maximum_window_deviation": round(worst, 4),
        "tightest_margin_codes": round(ALARM_LIMIT - worst, 4),
        "largest_window_within_limit": feasible_window,
    }
    low = min(codes.values()) / 255.0
    high = max(codes.values()) / 255.0
    result.files["lightbox-window.png"] = gray_png(preview, preview_support, low, max(low + 0.01, high))
    result.scope = {
        "source_id": source.id, "field": area.as_dict(),
        "window": window, "center_code": center,
    }
    result.hints = [
        "Lay the tape along the outer cell edges of the signed window bounds; every window cell needs a reading.",
        f"Set the single lightbox alarm to center code {center}; each window cell must stay within "
        f"{int(ALARM_LIMIT)} codes of it.",
        f"The signed window uses {count} cells and the tightest cell keeps "
        f"{result.fields['tightest_margin_codes']:g} codes of margin.",
    ]
    if worst > ALARM_LIMIT and best_feasible is not None:
        result.hints.append(
            f"The signed {count}-cell window exceeds the 8-code alarm span. The largest window that fits is "
            f"{feasible_window['rows']} × {feasible_window['columns']} "
            f"({feasible_window['cell_count']} cells, center {feasible_window['center_code']}, "
            f"margin {feasible_window['tightest_margin_codes']:g} codes); consider retaping there."
        )
    elif worst > ALARM_LIMIT:
        result.hints.append(
            "No 3 × 3 window stays within 8 codes of a single center code; "
            "recheck the lamp and flat control before issuing the window sheet."
        )
    return result


def relight_check(library: Library, board_id: str, sheet_id: str, flat: Original) -> Reading:
    sheet = library.reading(board_id, sheet_id)
    body = sheet["body"]
    if body.get("kind") != "lightbox-window":
        raise InputError("Choose a saved lightbox window sheet.")
    if flat.role != "flat":
        raise InputError("Choose a flat control original for the relight.")
    origin = body["originals"][0]
    if flat.frame.size != (origin["width"], origin["height"]):
        raise InputError(
            "The relight flat must have the same dimensions as the sheet original, "
            "taken from the same camera position."
        )
    fields = body["fields"]
    center = fields["center_code"]
    min_support = fields["minimum_coverage"]
    window_rows = [row for row in body["rows"] if row.get("in_window")]
    if len(window_rows) < MIN_SIDE * MIN_SIDE:
        raise InputError("The saved sheet has no valid signed window.")
    luma = flat.frame.luminance()
    support = flat.frame.valid
    result = Reading("lightbox-check", "Lightbox relight check")
    result.include(flat)
    for evidence in body["originals"]:
        result.originals.append(evidence)
    result.originals = list({item["id"]: item for item in result.originals}.values())
    preview = np.zeros((flat.frame.height, flat.frame.width), dtype=np.float32)
    preview_support = np.zeros((flat.frame.height, flat.frame.width), dtype=bool)
    missing = 0
    maximum = 0.0
    result.marks = [outline(Rect(**fields["window_bounds"]), "Window", "blue")]
    for saved in window_rows:
        cell = Rect(**saved["field"])
        fraction, code = _cell_code(luma, support, cell, min_support)
        if code is None:
            missing += 1
            deviation, status = None, "missing"
        else:
            deviation = round(abs(code - center), 4)
            maximum = max(maximum, deviation)
            status = "fail" if deviation > ALARM_LIMIT else "ok"
            preview[cell.slices] = code / 255.0
            preview_support[cell.slices] = support[cell.slices]
        result.rows.append({
            "cell": saved["cell"], "row": saved["row"], "column": saved["column"],
            "field": cell.as_dict(), "fraction": fraction,
            "sheet_code": saved["brightness_code"], "relight_code": code,
            "deviation_from_center": deviation, "status": status,
        })
        result.marks.append(outline(cell, str(saved["cell"]), "blue" if status == "ok" else "orange"))
    reasons = []
    if missing:
        reasons.append(f"{missing} window cell(s) could not be read (missing evidence).")
    if maximum > ALARM_LIMIT:
        reasons.append(
            f"Maximum deviation {maximum:g} codes exceeds the {int(ALARM_LIMIT)}-code alarm limit."
        )
    outcome = "pass" if not reasons else "fail"
    result.fields = {
        "sheet_reading": sheet["name"],
        "relight_original": flat.name,
        "center_code": center,
        "code_tolerance": int(ALARM_LIMIT),
        "window_cell_count": len(window_rows),
        "checked_cells": len(window_rows) - missing,
        "missing_cells": missing,
        "maximum_deviation": round(maximum, 4),
        "tightest_margin_codes": round(ALARM_LIMIT - maximum, 4) if not missing else None,
        "outcome": outcome,
        "failure_reasons": reasons,
    }
    result.files["lightbox-relight.png"] = gray_png(
        preview, preview_support, max(0.0, (center - ALARM_LIMIT) / 255.0),
        min(1.0, max(1 / 255, (center + ALARM_LIMIT) / 255.0)),
    )
    result.scope = {"sheet_reading_id": sheet_id, "source_id": flat.id}
    result.state = {
        "lightbox_check": {
            "sheet_id": sheet_id, "relight_source_id": flat.id, "outcome": outcome,
        }
    }
    if outcome == "pass":
        result.hints.append(
            f"Every signed window cell is within {int(ALARM_LIMIT)} codes of center {center}. "
            "Save this check to enable the lightbox availability confirmation."
        )
    else:
        result.hints.append(
            "The relight does not pass. The lightbox cannot be confirmed until a passing check is saved."
        )
        result.hints.extend(reasons)
    return result
