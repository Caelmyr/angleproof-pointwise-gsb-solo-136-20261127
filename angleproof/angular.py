"""Camera-angle signatures, supported transition bands and source review."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Iterable

import numpy as np

from .coverage import stack_limit
from .geometry import aligned, probe_registered
from .imaging import InputError, LUMA, Rect, angular_number, number, outline, quantiles
from .library import Original, Reading


@dataclass(frozen=True, slots=True)
class PatchPair:
    bright: Rect
    dark: Rect

    def as_dict(self) -> dict:
        return {"bright": self.bright.as_dict(), "dark": self.dark.as_dict()}


@dataclass(frozen=True, slots=True)
class AngleObservation:
    source_id: str
    name: str
    degree: float
    bright: float | None
    dark: float | None
    coverage: float
    high_clip: float
    bright_spread: float | None
    dark_spread: float | None

    @property
    def contrast(self) -> float | None:
        if self.bright is None or self.dark is None:
            return None
        total = self.bright + self.dark
        if total < 0.015:
            return None
        return (self.bright - self.dark) / total

    def row(self) -> dict:
        return {
            "source_id": self.source_id,
            "original": self.name,
            "angle_deg": self.degree,
            "bright_Y": _round(self.bright),
            "dark_Y": _round(self.dark),
            "signed_contrast": _round(self.contrast),
            "coverage": round(self.coverage, 6),
            "clipped_high": round(self.high_clip, 6),
            "bright_p90_p10": _round(self.bright_spread),
            "dark_p90_p10": _round(self.dark_spread),
        }


@dataclass(frozen=True, slots=True)
class Station:
    angle: float
    value: float
    source_ids: tuple[str, ...]
    spread: float
    coverage: float


@dataclass(frozen=True, slots=True)
class Zone:
    sign: int
    left: float
    right: float
    station_ids: tuple[str, ...]
    min_sample_contrast: float

    def as_dict(self) -> dict:
        return {
            "view": "Light patch" if self.sign > 0 else "Dark patch",
            "sign": self.sign,
            "from_deg": round(self.left, 6),
            "to_deg": round(self.right, 6),
            "width_deg": round(self.right - self.left, 6),
            "camera_originals": list(self.station_ids),
            "minimum_station_contrast": round(self.min_sample_contrast, 6),
        }


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _patch(
    plane: Original, photo: Original, crop: Rect,
) -> tuple[float | None, float | None, float, float]:
    rgb, valid = aligned(photo.frame, photo.placement, crop)
    base = plane.frame.valid[crop.slices]
    valid &= base
    fraction = valid.sum() / max(1, base.sum())
    if not valid.any():
        return None, None, float(fraction), 0.
    supported = rgb[valid] / 255.0
    luma = supported @ LUMA
    low, center, high = np.quantile(luma, (.1, .5, .9))
    clip = (supported >= 254.5 / 255).any(axis=1).mean()
    return float(center), float(high - low), float(fraction), float(clip)


def observations(plane: Original, photos: list[Original], pair: PatchPair) -> list[AngleObservation]:
    stack_limit(pair.bright, len(photos))
    stack_limit(pair.dark, len(photos))
    if pair.bright.intersection(pair.dark) is not None:
        raise InputError("The two chart patches must be separate rectangles.")
    if any(image.angle is None for image in photos):
        raise InputError("Angular readings require photographs with marked angles.")
    output = []
    for photo in sorted(photos, key=lambda item: (item.angle, item.id)):
        bright, spread_a, coverage_a, clip_a = _patch(plane, photo, pair.bright)
        dark, spread_b, coverage_b, clip_b = _patch(plane, photo, pair.dark)
        output.append(AngleObservation(
            photo.id, photo.name, photo.angle, bright, dark,
            min(coverage_a, coverage_b), max(clip_a, clip_b), spread_a, spread_b,
        ))
    return output


def _stations(
    values: list[AngleObservation], minimum_coverage: float, max_clip: float,
) -> tuple[list[Station | None], list[dict]]:
    groups: dict[float, list[AngleObservation]] = {}
    for observation in values:
        groups.setdefault(observation.degree, []).append(observation)
    readings: list[Station | None] = []
    station_rows = []
    for angle, group in groups.items():
        good = [
            value for value in group
            if value.contrast is not None and value.coverage >= minimum_coverage and value.high_clip <= max_clip
        ]
        scores = [item.contrast for item in good]
        if scores:
            value = float(np.median(scores))
            spread = max(scores) - min(scores)
            ids = tuple(item.source_id for item in good)
            min_cover = min(item.coverage for item in good)
            station = Station(angle, value, ids, spread, min_cover)
        else:
            station = None
        station_rows.append({
            "angle_deg": angle,
            "observed_contrast": _round(station.value) if station else None,
            "source_ids": list(station.source_ids) if station else [],
            "repeat_count": len(group),
            "accepted_count": len(good),
            "repeat_contrast_span": _round(station.spread) if station else None,
            "supported": station is not None,
        })
        readings.append(station)
    return readings, station_rows


def _cut(
    a: Station, b: Station, sign: int, threshold: float,
) -> tuple[float, float] | None:
    ay = a.value * sign
    by = b.value * sign
    if ay < threshold and by < threshold:
        return None
    if ay >= threshold and by >= threshold:
        return a.angle, b.angle
    crossing = a.angle + (b.angle - a.angle) * (threshold - ay) / (by - ay)
    if ay >= threshold:
        return a.angle, crossing
    return crossing, b.angle


def _expand(
    active: Zone | None,
    bounds: tuple[float, float],
    sign: int,
    a: Station,
    b: Station,
    cutoff: float,
) -> tuple[Zone, Zone | None]:
    lo, hi = bounds
    admitted = [item for item in (a, b) if item.value * sign >= cutoff]
    if not admitted:
        raise AssertionError("A clipped segment always includes at least one station")
    ids = tuple(item for station in admitted for item in station.source_ids)
    quality = min(item.value * sign for item in admitted)
    if active is not None and abs(active.right - lo) < 1e-7:
        show = tuple(dict.fromkeys((*active.station_ids, *ids)))
        return Zone(sign, active.left, hi, show, min(active.min_sample_contrast, quality)), None
    return Zone(sign, lo, hi, ids, quality), active


def _curve_segments(stations: list[Station | None], max_gap: float, max_disagreement: float) -> Iterable:
    for a, b in zip(stations, stations[1:]):
        if a is None or b is None:
            yield None
        elif b.angle - a.angle > max_gap or max(a.spread, b.spread) > max_disagreement:
            yield None
        else:
            yield a, b


def zones(
    stations: list[Station | None], threshold: float, max_gap: float, max_disagreement: float,
) -> list[Zone]:
    output = []
    for sign in (1, -1):
        active = None
        for pair in _curve_segments(stations, max_gap, max_disagreement):
            bounds = _cut(*pair, sign, threshold) if pair is not None else None
            if bounds is None:
                if active is not None:
                    output.append(active)
                    active = None
                continue
            active, ended = _expand(active, bounds, sign, *pair, threshold)
            if ended is not None:
                output.append(ended)
        if active is not None:
            output.append(active)
    return sorted(output, key=lambda z: (z.left, z.right, z.sign))


def _witness_islands(
    stations: list[Station | None], bands: list[Zone], threshold: float,
) -> list[dict]:
    isolated = []
    for position in stations:
        if position is None or abs(position.value) < threshold:
            continue
        if any(b.left <= position.angle <= b.right for b in bands):
            continue
        isolated.append({
            "angle_deg": position.angle,
            "absolute_contrast": abs(position.value),
            "originals": list(position.source_ids),
        })
    return isolated


def _chart(values: list[AngleObservation], bands: list[Zone], cutoff: float) -> dict:
    source = [
        {"x": v.degree, "y": _round(v.contrast), "source_id": v.source_id, "name": v.name}
        for v in values
    ]
    return {"points": source, "bands": [item.as_dict() for item in bands], "threshold": cutoff}


def contrast_curve(
    source: Original,
    photos: list[Original],
    pair: PatchPair,
    opts: dict,
) -> Reading:
    if len(photos) < 2:
        raise InputError("Attach at least two angled photos to map a view sweep.")
    minimum_coverage = number(opts.get("minimum_coverage", .75), "minimum patch support", .1, 1)
    max_clip = number(opts.get("max_clip", .2), "maximum bright saturation", 0, 1)
    max_gap = number(opts.get("max_gap", 10), "largest sampled angular gap", .2, 45)
    disagreement = number(opts.get("repeat_disagreement", .2), "repeat contrast disagreement", 0, 1.5)
    threshold = number(opts.get("threshold", .16), "contrast threshold", .01, .97)
    values = observations(source, photos, pair)
    candidates, stations = _stations(values, minimum_coverage, max_clip)
    ranges = zones(candidates, threshold, max_gap, disagreement)
    result = Reading("view-zones", "Readable angle bands")
    result.include(source, *photos)
    result.fields = {
        "zones": [entry.as_dict() for entry in ranges],
        "unique_angles": len(stations),
        "source_photographs": len(photos),
        "isolated_stations": _witness_islands(candidates, ranges, threshold),
        "threshold": threshold,
        "max_gap_deg": max_gap,
        "coverage_requirement": minimum_coverage,
        "patches": pair.as_dict(),
        "chart": _chart(values, ranges, threshold),
        "station_details": stations,
    }
    result.rows = [observation.row() for observation in values]
    result.marks = [outline(pair.bright, "First patch"), outline(pair.dark, "Second patch", "orange")]
    result.scope = {"source_id": source.id, "patches": pair.as_dict()}
    result.state = {
        "adopt": {"zones": {
            "ranges": result.fields["zones"],
            "patches": pair.as_dict(),
            "plane": source.id,
            "observations": [origin.id for origin in photos],
            "threshold": threshold,
        }},
    }
    result.hints.append(
        "Repeat shots share one station. An unsampled gap, clipped station, or conflicting repeats split the band."
    )
    return result


def zone_review(
    plane: Original, photos: list[Original], reading: dict, angle: object,
    location: tuple[float, float],
) -> Reading:
    requested = angular_number(angle)
    if reading.get("plane") != plane.id:
        raise InputError("Open the reference originally used to establish these angle bands.")
    if not Rect(0, 0, *plane.frame.size).contains(*location):
        raise InputError("Choose a reference point inside the original.")
    matches = [
        zone for zone in reading["ranges"]
        if zone["from_deg"] <= requested <= zone["to_deg"]
    ]
    if not matches:
        raise InputError("The requested angle is outside the adopted readable bands.")
    witnesses = {source_id for zone in matches for source_id in zone["camera_originals"]}
    queue = [photo for photo in photos if photo.id in witnesses]
    if not queue:
        raise InputError("No original from the adopted view band is available.")
    queue.sort(key=lambda item: (abs(item.angle - requested), item.name, item.id))
    first = queue[0]
    pixels = probe_registered(first.frame, first.placement, *location)
    result = Reading("band-probe", "Adopted band original check")
    result.include(plane, first)
    result.fields = {
        **pixels, "requested_angle_deg": requested,
        "photograph_angle_deg": first.angle, "original": first.name,
        "reference_x": location[0], "reference_y": location[1],
        "adopted_view": matches[0]["view"],
    }
    result.rows = [item for item in matches]
    result.scope = {"source_id": plane.id, "point": list(location)}
    result.hints.append("The closest captured station within this band supplies the reading.")
    return result


def compare_repeats(values: list[AngleObservation], threshold: float) -> list[dict]:
    groups: dict[float, list[AngleObservation]] = {}
    for item in values:
        groups.setdefault(item.degree, []).append(item)
    rows = []
    for angle, group in groups.items():
        contrasts = np.array([
            entry.contrast for entry in group if entry.contrast is not None
        ])
        if len(contrasts) < 2:
            continue
        group_range = float(np.ptp(contrasts))
        rows.append({
            "angle_deg": angle, "photos": len(contrasts),
            "contrast_p10_median_p90": quantiles(contrasts), "contrast_span": round(group_range, 6),
            "paired_disagreement": bool(group_range > threshold),
        })
    return rows


def repeats(
    source: Original, photos: list[Original], pair: PatchPair, limit: float,
) -> Reading:
    items = observations(source, photos, pair)
    rows = compare_repeats(items, limit)
    if not rows:
        raise InputError("Make at least two observations of the same angle.")
    result = Reading("repeatability", "Capture repeatability")
    result.include(source, *photos)
    all_spans = [row["contrast_span"] for row in rows]
    result.fields = {
        "repeated_stations": len(rows),
        "largest_contrast_span": max(all_spans),
        "rms_station_span": round(sqrt(sum(span**2 for span in all_spans) / len(all_spans)), 6),
        "over_limit": sum(row["paired_disagreement"] for row in rows),
        "limit": limit,
    }
    result.rows = rows
    result.marks = [outline(pair.bright, "First patch"), outline(pair.dark, "Second patch", "orange")]
    result.scope = {"source_id": source.id, "patches": pair.as_dict()}
    return result
