"""View extraction and interlacing on a retained oriented production scan."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .coverage import detail_limit
from .geometry import aligned, grids, sample
from .imaging import InputError, Rect, integer, number, outline, quantiles, rgba_values, to_png
from .library import Original, Reading
from .optics import Lens, phase_probe


@dataclass(frozen=True, slots=True)
class ViewPlan:
    lens: Lens
    slots: int
    reverse: bool

    @classmethod
    def read(cls, lens: Lens, opts: dict) -> ViewPlan:
        slots = integer(opts.get("view_count", opts.get("views", 3)), "number of views", 2, 12)
        return cls(lens, slots, bool(opts.get("reverse", False)))

    def phase_center(self, view: int) -> float:
        index = self.slots - view if self.reverse else view - 1
        return (index + .5) / self.slots

    def slot_of(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        phase = self.lens.phase(x, y)
        index = np.minimum((phase * self.slots).astype(int), self.slots - 1)
        return self.slots - 1 - index if self.reverse else index

    def record(self) -> dict:
        return {"lens": self.lens.as_dict(), "views": self.slots, "reverse": self.reverse}


def _lens_limits(lens: Lens, area: Rect) -> tuple[int, int]:
    if area.w < lens.pitch * 2:
        raise InputError("The extraction crop should span two or more lens ribs.")
    x = np.array([area.x, area.right - 1, area.x, area.right - 1])
    y = np.array([area.y, area.y, area.bottom - 1, area.bottom - 1])
    positions = lens.coordinate(x, y)
    return int(np.floor(positions.min())), int(np.ceil(positions.max()))


def _sample_offsets(plan: ViewPlan, method: str) -> np.ndarray:
    if method == "center":
        return np.array([0.])
    if method == "mean":
        return np.linspace(-.33 / plan.slots, .33 / plan.slots, 5)
    raise InputError("Choose center-line or inner-band extraction.")


def _extract(
    source: Original,
    area: Rect,
    plan: ViewPlan,
    view: int,
    method: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    detail_limit(area, "extraction")
    lo, hi = _lens_limits(plan.lens, area)
    y = np.arange(area.y, area.bottom)[:, None]
    lens_ids = np.arange(lo, hi + 1)[None, :]
    phase = plan.phase_center(view)
    frame = source.frame
    valid = np.ones((area.h, hi - lo + 1), dtype=bool)
    offsets = _sample_offsets(plan, method)
    values = np.zeros((*valid.shape, 3), dtype=np.float32)
    for offset in offsets:
        x = plan.lens.column(lens_ids, y, phase + offset)
        rgb, support = sample(frame.rgb, frame.valid, x, np.broadcast_to(y, x.shape))
        valid &= support & (x >= area.x) & (x <= area.right - 1)
        values += rgb / len(offsets)
    return values, valid, lo


def extracted_view(
    source: Original,
    area: Rect,
    plan: ViewPlan,
    view: int,
    method: str,
) -> Reading:
    values, support, first = _extract(source, area, plan, view, method)
    if not support.any():
        raise InputError("There are no supported slots for this view in the extraction crop.")
    height, width = support.shape
    count_column = support.sum(axis=0)
    count_row = support.sum(axis=1)
    result = Reading("extract", "View extracted from the scan")
    result.include(source)
    result.fields = {
        "view": view,
        "source_field": area.as_dict(),
        "output_width_ribs": width,
        "output_height_original_rows": height,
        "first_lens_index": first,
        "supported_output_pixels": int(support.sum()),
        "output_support": round(float(support.mean()), 6),
        "row_support_min_median_max": quantiles(count_row, (0., .5, 1.)),
        "view_plan": plan.record(),
        "aperture": method,
    }
    result.rows = [
        {"output_x": idx, "lens_index": first + idx, "supported_original_rows": int(count)}
        for idx, count in enumerate(count_column)
    ]
    result.files[f"view-{view:02d}.png"] = to_png(rgba_values(values, support))
    result.marks = [outline(area, "Extraction field"), *plan.lens.marks(area)]
    result.scope = {"source_id": source.id, "field": area.as_dict()}
    result.state["extraction"] = {"first_lens": first, "width": width, "view": view, "method": method}
    result.hints.append("Each output column represents one physical rib. Alpha marks unsupported source samples.")
    return result


def extraction_backcheck(
    source: Original, area: Rect, plan: ViewPlan, view: int,
    method: str, locator: tuple[float, float],
) -> Reading:
    """Check the source apertures for a requested output position."""
    first, last = _lens_limits(plan.lens, area)
    x = integer(locator[0], "extracted column", 0, last - first)
    y = integer(locator[1], "extracted row", 0, area.h - 1)
    absolute_y = y + area.y
    centers = plan.lens.column(first + x, absolute_y, plan.phase_center(view) + _sample_offsets(plan, method))
    center = float(plan.lens.column(first + x, absolute_y, plan.phase_center(view)))
    coords = np.full(centers.shape, absolute_y, dtype=float)
    values, support = sample(source.frame.rgb, source.frame.valid, centers, coords)
    support &= (centers >= area.x) & (centers <= area.right - 1)
    result = Reading("extraction-probe", "Extracted pixel source aperture")
    result.include(source)
    result.fields = {
        "output_x": x, "output_y": y, "scan_center_x": round(center, 6),
        "source_y": absolute_y, "lens_index": first + x, "view": view,
        "valid": bool(support.all()),
        "extracted_rgb": np.round(values.mean(axis=0), 5).tolist() if support.all() else None,
    }
    result.rows = [
        {"scan_x": round(float(c), 6), "scan_y": absolute_y, "supported": bool(flag),
         "interpolated_rgb": np.round(rgb, 5).tolist() if flag else None}
        for c, flag, rgb in zip(centers, support, values, strict=True)
    ]
    result.scope = {"source_id": source.id, "field": area.as_dict()}
    return result


def _validate_render(
    source: Original, area: Rect, plan: ViewPlan, views: list[Original],
) -> None:
    detail_limit(area, "interlacing")
    if len(views) != plan.slots:
        raise InputError("Select one artwork original for every view slot.")
    if len({view.id for view in views}) != len(views):
        raise InputError("Select different artwork originals for each slot.")
    if plan.lens.pitch <= plan.slots:
        raise InputError("Rib pitch should exceed the number of artwork slots.")
    if any(item.frame.size != source.frame.size and item.placement.kind == "identity" for item in views):
        raise InputError("Place artwork from differently sized originals in the reference plane.")


def render_artwork(
    source: Original, area: Rect, plan: ViewPlan, views: list[Original],
) -> Reading:
    _validate_render(source, area, plan, views)
    x, y = grids(area)
    view_slots = plan.slot_of(x, y)
    output = np.zeros((area.h, area.w, 3), dtype=np.float32)
    alpha = np.zeros((area.h, area.w), dtype=bool)
    original = source.frame.valid[area.slices]
    result = Reading("interlace", "Interlaced artwork proof")
    result.include(source, *views)
    for idx, image in enumerate(views):
        rgb, support = aligned(image.frame, image.placement, area)
        slots = (view_slots == idx) & original
        valid = slots & support
        output[valid] = rgb[valid]
        alpha |= valid
        requested = int(slots.sum())
        completed = int(valid.sum())
        result.rows.append({
            "view": idx + 1,
            "artwork": image.name,
            "requested_print_pixels": requested,
            "supported_print_pixels": completed,
            "unsupported": requested - completed,
            "phase_center": round(plan.phase_center(idx + 1), 7),
        })
    result.files["interlaced-artwork.png"] = to_png(rgba_values(output, alpha))
    result.fields = {
        "field": area.as_dict(),
        "view_plan": plan.record(),
        "print_pixels": int(original.sum()),
        "supported": int(alpha.sum()),
    }
    result.marks = [outline(area, "Interlace field"), *plan.lens.marks(area)]
    result.scope = {"source_id": source.id, "field": area.as_dict()}
    result.hints.append("Scale the print to the lens pitch using the physical ruler, and disable printer fit-to-page.")
    return result


def slot_inspection(
    source: Original, area: Rect, plan: ViewPlan, location: tuple[float, float],
) -> Reading:
    x, y = location
    if not area.contains(x, y):
        raise InputError("Read a pixel within the selected view-slot field.")
    probe = phase_probe(plan.lens, x, y, plan.slots)
    slot = int(plan.slot_of(np.asarray(x), np.asarray(y))) + 1
    ix, iy = int(round(x)), int(round(y))
    result = Reading("slot", "View-slot pixel probe")
    result.include(source)
    result.fields = {
        **probe,
        "view_slot": slot, "reverse": plan.reverse,
        "x": ix, "y": iy, "original_rgba": source.frame.rgba[iy, ix].tolist(),
        "opaque": bool(source.frame.valid[iy, ix]),
    }
    row_records = []
    for selected in range(1, plan.slots + 1):
        ridge = probe["lens_floor"]
        centerline = float(plan.lens.column(ridge, y, plan.phase_center(selected)))
        row_records.append({
            "view": selected,
            "same_rib_center_x": round(centerline, 6),
            "center_in_field": area.contains(centerline, y),
        })
    result.rows = row_records
    result.marks = [outline(area), *plan.lens.marks(area)]
    result.scope = {"source_id": source.id, "point": [x, y]}
    return result
