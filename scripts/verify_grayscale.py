"""Functional checks for the joint gray-scale chain and common-range color gating.

Run with the isolated interpreter:

    python3 -I scripts/verify_grayscale.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Under -I the ambient PYTHONPATH is ignored; the locked runtime packages live in
# this provisioned directory. Add it before the project root, never the CWD.
_DEPENDENCIES = Path("/opt/pointwise-env/site-packages")
if _DEPENDENCIES.is_dir() and str(_DEPENDENCIES) not in sys.path:
    sys.path.insert(0, str(_DEPENDENCIES))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from angleproof.grayscale import build as build_chain  # noqa: E402
from angleproof.imaging import Frame, Rect  # noqa: E402
from angleproof.library import Library, Original  # noqa: E402
from angleproof.color import compare  # noqa: E402

LEVELS = [0.13, 0.29, 0.46, 0.65, 0.83]
W, H = 120, 90
CELL_W = 20
CHART = Rect(10, 60, CELL_W * 5, 20)


def make_frame(colors: np.ndarray, alpha: np.ndarray | None = None) -> Frame:
    rgba = np.dstack((colors, np.full(colors.shape[:2], 255, np.uint8) if alpha is None else alpha))
    return Frame(rgba.astype(np.uint8), "PNG", "RGBA")


def chart_photo(name: str, gain: float, offset: float, *, missing=(), clipped=(), alpha_hole=()) -> Original:
    rgb = np.full((H, W, 3), 128, np.float64)
    alpha = np.full((H, W), 255, np.uint8)
    for index, nominal in enumerate(LEVELS):
        x0 = CHART.x + index * CELL_W
        if index in missing:
            # The card has not entered the frame yet: no supported reading at all.
            alpha[:, x0:x0 + CELL_W] = 0
            continue
        if index in clipped:
            # An overexposed step sits far above the brightest standard level.
            value = 0.97
        else:
            value = float(np.clip(gain * nominal + offset, 0, 1))
        rgb[:, x0:x0 + CELL_W] = round(value * 255)
        if index in alpha_hole:
            alpha[:, x0:x0 + CELL_W] = 0
    frame = make_frame(rgb, alpha)
    metadata = {
        "id": name, "name": name, "role": "photo", "angle": 0.0, "placement": None,
        "width": W, "height": H, "image_format": "PNG", "digest": name, "filename": name,
        "settings": {},
    }
    return Original(metadata, frame)


def plane_original() -> Original:
    rgb = np.full((H, W, 3), 128, np.uint8)
    for index, nominal in enumerate(LEVELS):
        x0 = CHART.x + index * CELL_W
        rgb[:, x0:x0 + CELL_W] = round(nominal * 255)
    metadata = {
        "id": "plane", "name": "Control card", "role": "target", "angle": None, "placement": None,
        "width": W, "height": H, "image_format": "PNG", "digest": "plane", "filename": "plane",
        "settings": {},
    }
    return Original(metadata, make_frame(rgb))


def main() -> None:
    plane = plane_original()
    # The stack budget is meant for full image reads; the chart tool only reads cells.
    failures: list[str] = []

    def check(label: str, condition: bool, detail: str = "") -> None:
        print(("ok   " if condition else "FAIL ") + label + (f" — {detail}" if detail and not condition else ""))
        if not condition:
            failures.append(label)

    # 1. Anchor with two photos at different exposures: both join through shared levels.
    anchor = chart_photo("p0", 1.0, 0.0)
    darker = chart_photo("p1", 0.8, 0.04)  # every cell still inside tolerance
    reading = build_chain(
        plane, [anchor, darker], CHART, LEVELS, "across",
        {"fit_tolerance": 0.05, "preference": "preserve_dark"},
    )
    fit_rows = {row["photo"]: row for row in reading.fields["photo_fits"]}
    check("two participating photos", reading.fields["participating_photographs"] == 2)
    check("all five levels retained per photo",
          all(len(row["retained_levels"]) == 5 for row in fit_rows.values()))
    check("residuals inside tolerance",
          all(row["max_residual"] <= 0.05 for row in fit_rows.values()))
    check("one correction per photo", len(fit_rows) == 2)

    # 2. A photo entering mid-scale (first cells missing) joins with an ordered
    # assignment; the geometric cell numbers are the preferred recognition.
    partial = chart_photo("p2", 1.0, 0.0, missing=(0, 1))
    reading = build_chain(
        plane, [anchor, partial], CHART, LEVELS, "across",
        {"fit_tolerance": 0.05, "preference": "preserve_dark"},
    )
    partial_fit = next(row for row in reading.fields["photo_fits"] if row["photo"] == "p2")
    check("mid-entry photo keeps ordered levels 3-5", partial_fit["retained_levels"] == [3, 4, 5])
    check("level order preserved and unique",
          partial_fit["retained_levels"] == sorted(set(partial_fit["retained_levels"])))

    # 3. A photo whose brightest cells are overexposed: those steps are excluded
    # as brighter than the lightest standard level.
    bright = chart_photo("p3", 1.0, 0.0, clipped=(3, 4))
    reading = build_chain(
        plane, [anchor, bright], CHART, LEVELS, "across",
        {"fit_tolerance": 0.05, "max_clipping": 0.2, "preference": "preserve_dark"},
    )
    bright_fit = next(row for row in reading.fields["photo_fits"] if row["photo"] == "p3")
    check("overexposed bright steps excluded", bright_fit["retained_levels"] == [1, 2, 3])

    # 4. A photo with an alpha hole over one cell (card partly out of frame).
    holed = chart_photo("p4", 1.0, 0.0, alpha_hole=(0,))
    reading = build_chain(
        plane, [anchor, holed], CHART, LEVELS, "across",
        {"fit_tolerance": 0.05, "preference": "preserve_dark"},
    )
    holed_fit = next(row for row in reading.fields["photo_fits"] if row["photo"] == "p4")
    check("unsupported cell skipped, ordered levels retained",
          holed_fit["retained_levels"] == [2, 3, 4, 5])

    # 5. A photo that cannot share two measured levels is excluded with a stated reason.
    lonely = chart_photo("p5", 1.0, 0.0, missing=(0, 1, 2, 3))  # only level 5 readable
    reading = build_chain(
        plane, [anchor, lonely], CHART, LEVELS, "across",
        {"fit_tolerance": 0.05, "preference": "preserve_dark"},
    )
    check("single-shared-level photo excluded",
          reading.fields["participating_photographs"] == 1 and
          reading.fields["excluded_photographs"][0]["photo"] == "p5")

    # 6. No feasible chain at all raises an operator error. With two bent cells
    # and a requirement that the first photograph hold at least four levels, no
    # affine correction survives the tight tolerance, so the anchor cannot form.
    nonlinear_anchor = chart_photo("p7", 1.0, 0.0)
    nonlinear_anchor.frame.rgba[60:80, CHART.x + 1 * CELL_W:CHART.x + 2 * CELL_W, :3] = 60
    nonlinear_anchor.frame.rgba[60:80, CHART.x + 3 * CELL_W:CHART.x + 4 * CELL_W, :3] = 220
    try:
        build_chain(plane, [nonlinear_anchor, anchor], CHART, LEVELS, "across",
                    {"fit_tolerance": 0.002, "minimum_anchor_levels": 4,
                     "preference": "preserve_dark"})
        check("tight tolerance rejects the chain", False)
    except Exception as exc:  # noqa: BLE001
        check("tight tolerance rejects the chain", "tolerance" in str(exc) or "levels" in str(exc), str(exc))

    # 7. Both preference schemes are reported; dark preference keeps more dark shared levels.
    # Build a photo whose geometric fit would drop a dark cell but a shifted mapping keeps it.
    shifted = chart_photo("p6", 1.0, 0.0, missing=(0,))  # only 4 cells; best map is levels 1->2 ... 4->5 or skip+map
    reading = build_chain(
        plane, [anchor, shifted], CHART, LEVELS, "across",
        {"fit_tolerance": 0.05, "preference": "preserve_dark"},
    )
    check("both scheme summaries present",
          "selected_scheme" in reading.fields and "other_preference_scheme" in reading.fields)
    check("adoptable state carries grayscale record", "grayscale" in reading.state.get("adopt", {}))

    # 8. Color comparison with the adopted chain: no-common-range pixels are gated out.
    field = Rect(0, 0, W, 40)
    record = reading.state["adopt"]["grayscale"]
    # The comparison field is the uniform background (luma ~0.502). The darker
    # photo shifts it below the lowest shared bracketing level on some pixels.
    a = anchor
    b = shifted
    color_reading = compare(plane, a, b, field, None, 8.0, False, record)
    check("color reading records shared levels",
          len(color_reading.fields["shared_bracketing_levels"]) >= 2)
    check("no-common-range pixels counted",
          color_reading.fields["common_range_pixels"] +
          color_reading.fields["no_common_range_pixels"] == color_reading.fields["support"])
    check("no-common-range overlay artifact", "no-common-range.png" in color_reading.files)
    check("support only counts bracketed pixels",
          color_reading.fields["support"] == color_reading.fields["common_range_pixels"])
    # 9. A non-participating photo in color compare is refused rather than silently compared.
    record_partial = build_chain(
        plane, [anchor, partial], CHART, LEVELS, "across",
        {"fit_tolerance": 0.05, "preference": "preserve_dark"},
    ).state["adopt"]["grayscale"]
    try:
        compare(plane, anchor, lonely, field, None, 8.0, False, record_partial)
        check("excluded photo cannot be color-compared", False)
    except Exception as exc:  # noqa: BLE001
        check("excluded photo cannot be color-compared", "gray-scale chain" in str(exc), str(exc))

    # 10. Without an adopted chain the legacy relative comparison still works.
    legacy_a = chart_photo("la", 1.0, 0.0)
    legacy_b = chart_photo("lb", 0.55, 0.02)
    legacy = compare(plane, legacy_a, legacy_b, field, None, 8.0, False, None)
    check("legacy comparison stays available", "grayscale_chain" not in legacy.fields)

    # 11. Library migration: adopting the record persists and reloads through SQLite.
    with tempfile.TemporaryDirectory() as tmp:
        library = Library(Path(tmp))
        board = library.create_board("chain board")
        updated = library.set_settings(board["id"], grayscale=record)
        check("grayscale persisted on board", updated["grayscale"] is not None
              and updated["grayscale"]["plane_id"] == plane.id)
        reloaded = library.board(board["id"])
        check("grayscale reloads", reloaded["grayscale"]["photos"] == record["photos"])
        check("migration column exists", "grayscale" in reloaded)

    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {failures}")
        raise SystemExit(1)
    print("all gray-scale chain checks passed")


if __name__ == "__main__":
    main()
