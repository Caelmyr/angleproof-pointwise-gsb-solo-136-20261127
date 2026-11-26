"""Observing-station geometry and continuous angular reading support."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan, atan2, degrees, hypot, radians, tan

import numpy as np
from scipy import ndimage

from .coverage import detail_limit, stack_limit
from .geometry import Placement, aligned, probe_registered
from .imaging import InputError, LUMA, Rect, angular_number, dot, integer, number, outline, quantiles, rgba_values, segment
from .library import Original, Reading


@dataclass(frozen=True, slots=True)
class ViewingRig:
    distance_mm: float
    pivot_mm: float
    zero_deg: float
    coordinate: str

    @classmethod
    def read(cls, input: dict) -> ViewingRig:
        coordinate = input.get("station_axis", "carriage")
        if coordinate not in {"carriage", "radius"}:
            raise InputError("Choose a straight carriage or a circular viewing rail.")
        return cls(
            number(input.get("distance_mm", 500), "viewing distance", 5., 100_000),
            number(input.get("pivot_mm", 0), "rail zero offset", -10_000, 10_000),
            number(input.get("zero_angle_deg", 0), "zero-angle correction", -30, 30),
            coordinate,
        )

    def station(self, measured_angle: float) -> float:
        angle = radians(measured_angle - self.zero_deg)
        if abs(angle) >= radians(89):
            raise InputError("The corrected viewing angle lies too close to the sheet plane.")
        if self.coordinate == "carriage":
            return self.pivot_mm + tan(angle) * self.distance_mm
        return self.pivot_mm + angle * self.distance_mm

    def angle(self, station: float) -> float:
        ratio = (station - self.pivot_mm) / self.distance_mm
        ray = atan(ratio) if self.coordinate == "carriage" else ratio
        return degrees(ray) + self.zero_deg


def rail_report(photos: list[Original], rig: ViewingRig, options: dict) -> Reading:
    low = number(options.get("first_station", -100), "first rail station", -100_000, 100_000)
    high = number(options.get("last_station", 100), "last rail station", -100_000, 100_000)
    if low >= high:
        raise InputError("The first rail station should be smaller than the last.")
    trial_count = integer(options.get("positions", 9), "number of rail marks", 2, 100)
    captures = sorted(
        ((rig.station(pic.angle), pic) for pic in photos if pic.angle is not None),
        key=lambda entry: (entry[0], entry[1].id),
    )
    result = Reading("rail", "Viewing station scale")
    result.include(*photos)
    result.fields = {
        "distance_mm": rig.distance_mm,
        "zero_mm": rig.pivot_mm,
        "zero_angle_deg": rig.zero_deg,
        "track": rig.coordinate,
        "limit_mm": [low, high],
        "span_deg": [round(rig.angle(low), 6), round(rig.angle(high), 6)],
        "captured_on_track": sum(low <= station <= high for station, _ in captures),
        "physical_stations": [
            {"source": photo.name, "angle": photo.angle, "position_mm": round(station, 6)}
            for station, photo in captures
        ],
    }
    for mm in np.linspace(low, high, trial_count):
        nearest = min(captures, key=lambda entry: abs(entry[0] - mm), default=None)
        result.rows.append({
            "station_mm": round(float(mm), 6),
            "observing_angle": round(rig.angle(mm), 6),
            "nearest_photo": nearest[1].name if nearest else None,
            "distance_from_capture_mm": round(float(abs(nearest[0] - mm)), 6) if nearest else None,
        })
    result.hints.append("The rail uses the measured distance and a planar sheet. A camera's focal length is not used.")
    return result


def angular_probe(
    plane: Original,
    photos: list[Original],
    where: tuple[float, float],
    half_width: int,
) -> Reading:
    if not Rect(0, 0, *plane.frame.size).contains(*where):
        raise InputError("Mark a point on the reference plane.")
    mid_x, mid_y = map(round, where)
    area = Rect(
        max(0, mid_x - half_width), max(0, mid_y - half_width),
        min(plane.frame.width, mid_x + half_width + 1) - max(0, mid_x - half_width),
        min(plane.frame.height, mid_y + half_width + 1) - max(0, mid_y - half_width),
    )
    result = Reading("angle-pixels", "Same location across capture angles")
    result.include(plane, *photos)
    result.marks = [dot(*where, "Reference point"), outline(area, "Neighborhood")]
    central = []
    for capture in sorted(photos, key=lambda item: (item.angle, item.id)):
        field, support = aligned(capture.frame, capture.placement, area)
        support &= plane.frame.valid[area.slices]
        pixels = probe_registered(capture.frame, capture.placement, *where)
        rgb = field[support]
        mean = None
        median = None
        if len(rgb):
            lum = rgb @ LUMA / 255
            mean = round(float(lum.mean()), 6)
            median = np.round(np.median(rgb, axis=0), 6).tolist()
        point_luma = None
        if pixels["registered_rgb"]:
            point_luma = round(float(np.array(pixels["registered_rgb"]) @ LUMA / 255), 6)
            central.append(point_luma)
        result.rows.append({
            "angle_deg": capture.angle,
            "name": capture.name,
            "source_id": capture.id,
            "x_in_photo": pixels["source_x"],
            "y_in_photo": pixels["source_y"],
            "nearest_original_RGBA": pixels["nearest_original"],
            "central_rgb": pixels["registered_rgb"],
            "central_luma": point_luma,
            "patch_support": int(support.sum()),
            "patch_mean_luma": mean,
            "patch_RGB_median": median,
        })
    result.fields = {
        "coordinate": list(where), "support_rect": area.as_dict(),
        "supported_central_samples": len(central), "central_luma_quantiles": quantiles(np.array(central)),
        "chart": {"points": [{"x": row["angle_deg"], "y": row["central_luma"]} for row in result.rows]},
    }
    result.scope = {"source_id": plane.id, "point": list(where)}
    return result


def _region_uv(width: int, height: int, grid: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0, width - 1, grid)
    y = np.linspace(0, height - 1, grid)
    return np.meshgrid(x, y)


def displacement(
    reference: Original,
    left: Original,
    right: Original,
    area: Rect,
    grid: int,
    physical_scale: dict | None,
) -> Reading:
    x_base, y_base = _region_uv(area.w, area.h, grid)
    x_base, y_base = x_base + area.x, y_base + area.y
    ax, ay, good_a = left.placement.xy(x_base, y_base)
    bx, by, good_b = right.placement.xy(x_base, y_base)
    result = Reading("displacement", "Reference coordinates on two originals")
    result.include(reference, left, right)
    result.marks = [outline(area, "Marker grid")]
    common = 0
    for x, y, lx, ly, rx, ry, known in zip(
        x_base.ravel(), y_base.ravel(), ax.ravel(), ay.ravel(), bx.ravel(), by.ravel(),
        (good_a & good_b).ravel(), strict=True,
    ):
        if not known:
            continue
        ls = probe_registered(left.frame, left.placement, float(x), float(y))
        rs = probe_registered(right.frame, right.placement, float(x), float(y))
        both = ls["supported"] and rs["supported"]
        common += both
        dx, dy = float(rx - lx), float(ry - ly)
        norm = hypot(dx, dy)
        vertex = [
            "photo A" if ls["supported"] else "",
            "photo B" if rs["supported"] else "",
        ]
        result.rows.append({
            "reference_x": round(float(x), 6), "reference_y": round(float(y), 6),
            "left_native": [round(float(lx), 6), round(float(ly), 6)],
            "right_native": [round(float(rx), 6), round(float(ry), 6)],
            "original_shift_dx": round(dx, 6), "original_shift_dy": round(dy, 6),
            "native_distance": round(norm, 6),
            "available": [item for item in vertex if item],
        })
        if both and norm > .1:
            scale = min(9. / norm, 1.)
            start = (float(x), float(y))
            end = (float(x + dx * scale), float(y + dy * scale))
            result.marks.append(segment(start, end, "", "orange"))
    result.fields = {
        "tracked_points": len(result.rows), "supported_in_both": common, "grid": grid,
        "mean_native_shift": round(float(np.mean([item["native_distance"] for item in result.rows])), 6)
        if result.rows else None,
        "note": "The displacement is in the two camera coordinate systems, before resampling.",
    }
    if physical_scale:
        result.fields["reference_marker_stride_mm"] = [
            round((area.w - 1) / (grid - 1) / physical_scale["px_per_mm"], 6),
            round((area.h - 1) / (grid - 1) / physical_scale["px_per_mm"], 6),
        ]
    result.scope = {"source_id": reference.id, "field": area.as_dict()}
    return result


def field_sweep(
    plane: Original, photos: list[Original], area: Rect,
    threshold: float, min_samples: int,
) -> Reading:
    detail_limit(area, "motion amplitude")
    stack_limit(area, len(photos))
    if len(photos) < min_samples:
        raise InputError("Choose enough originals for the required sample count.")
    shape = (area.h, area.w)
    candidate_min = np.full(shape, 2., dtype=np.float32)
    candidate_max = np.full(shape, -1., dtype=np.float32)
    winner_min = np.zeros(shape, dtype=np.uint8)
    winner_max = np.zeros(shape, dtype=np.uint8)
    counts = np.zeros(shape, dtype=np.uint8)
    result = Reading("motion-amplitude", "Angle-dependent brightness swing")
    result.include(plane, *photos)
    rows = []
    for index, photo in enumerate(photos, 1):
        rgb, supported = aligned(photo.frame, photo.placement, area)
        supported &= plane.frame.valid[area.slices]
        luma = rgb @ LUMA / 255.
        lower = (luma < candidate_min) & supported
        higher = (luma > candidate_max) & supported
        candidate_min[lower] = luma[lower]
        candidate_max[higher] = luma[higher]
        winner_min[lower] = index
        winner_max[higher] = index
        counts += supported
        rows.append({
            "source_id": photo.id, "name": photo.name, "angle": photo.angle,
            "valid": int(supported.sum()), "median_luma": quantiles(luma[supported], (.5,))[0],
        })
    valid = counts >= min_samples
    if not valid.any():
        raise InputError("No locations have the requested number of supported capture angles.")
    movement = candidate_max - candidate_min
    affected = valid & (movement >= threshold)
    labels, n = ndimage.label(affected)
    objects = ndimage.find_objects(labels)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    from .imaging import gray_png
    result.files["angle-brightness-span.png"] = gray_png(movement, valid)
    result.fields = {
        "field": area.as_dict(), "max_minus_min_p10_p50_p90": quantiles(movement[valid]),
        "total_supported": int(valid.sum()), "affected": int(affected.sum()),
        "threshold": threshold, "minimum_samples": min_samples,
        "photographs": rows,
    }
    result.marks = [outline(area, "Angular swing field")]
    for identity in np.argsort(sizes[1:])[::-1][:24] + 1:
        if sizes[identity] < 3:
            continue
        sy, sx = objects[identity - 1]
        bounds = Rect(area.x + sx.start, area.y + sy.start, sx.stop - sx.start, sy.stop - sy.start)
        selection = labels[sy, sx] == identity
        local_y, local_x = np.unravel_index(
            np.argmax(np.where(selection, movement[sy, sx], -1)),
            selection.shape,
        )
        y, x = sy.start + local_y, sx.start + local_x
        dark, bright = photos[winner_min[y, x] - 1], photos[winner_max[y, x] - 1]
        result.rows.append({
            "region": bounds.as_dict(), "pixels": int(sizes[identity]),
            "max_span": round(float(movement[y, x]), 6),
            "witness_x": int(x + area.x), "witness_y": int(y + area.y),
            "low_angle": dark.angle, "high_angle": bright.angle,
            "low_original": dark.name, "high_original": bright.name,
        })
        result.marks.append(outline(bounds, "Swing", "orange"))
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    result.hints.append("The map uses extrema of photographed samples. It does not predict unobserved angles.")
    return result
