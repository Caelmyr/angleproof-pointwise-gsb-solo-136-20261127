"""Edge target inspection with geometry-aware ESF and frequency readings."""

from __future__ import annotations

from dataclasses import dataclass
from math import degrees

import numpy as np
from scipy import ndimage, signal

from .coverage import detail_limit
from .geometry import aligned
from .imaging import InputError, LUMA, Rect, outline, quantiles, segment
from .library import Original, Reading


@dataclass(frozen=True, slots=True)
class Edge:
    axis_x: float
    axis_y: float
    x: float
    y: float
    model_spread: float
    anchors: int

    def offsets(self, area: Rect) -> np.ndarray:
        y, x = np.ogrid[area.y:area.bottom, area.x:area.right]
        return (x - self.x) * self.axis_x + (y - self.y) * self.axis_y


def _coordinates(gradient: np.ndarray, support: np.ndarray, along_x: bool) -> tuple[np.ndarray, np.ndarray]:
    if not along_x:
        gradient = gradient.T
        support = support.T
    support = ndimage.binary_erosion(support, iterations=1, border_value=0)
    strongest = np.where(support, np.abs(gradient), 0).argmax(axis=1)
    y = np.arange(gradient.shape[0])
    peak = gradient[y, strongest]
    chosen = (np.abs(peak) > .012) & (strongest > 0) & (strongest < gradient.shape[1] - 1)
    if not chosen.any():
        raise InputError("The selected field has no consistent, supported edge.")
    # Refine the gradient peak using its immediate three samples over the same direction.
    row = y[chosen]
    center = strongest[chosen]
    left = np.abs(gradient[row, center - 1])
    middle = np.abs(gradient[row, center])
    right = np.abs(gradient[row, center + 1])
    shift = .5 * (left - right) / np.minimum(left - 2 * middle + right, -1e-7)
    normal = center + np.clip(shift, -.5, .5)
    return row.astype(float), normal


def _line(points: np.ndarray, normal: np.ndarray) -> tuple[float, float, np.ndarray]:
    coeff = np.polyfit(points, normal, 1)
    available = np.ones(len(points), dtype=bool)
    for _ in range(4):
        residual = normal - (coeff[0] * points + coeff[1])
        center = np.median(residual[available])
        mad = np.median(np.abs(residual[available] - center))
        keep = np.abs(residual - center) <= max(.35, 3.4 * mad)
        if keep.sum() < max(7, len(points) * .45):
            break
        available = keep
        coeff = np.polyfit(points[keep], normal[keep], 1)
    return float(coeff[0]), float(coeff[1]), available


def edge_fit(luma: np.ndarray, support: np.ndarray, selection: Rect, direction: str) -> Edge:
    if selection.w < 14 or selection.h < 14:
        raise InputError("Use an edge field at least 14 pixels across and 14 down.")
    gx = ndimage.sobel(luma, axis=1) / 8
    gy = ndimage.sobel(luma, axis=0) / 8
    if direction == "auto":
        core = ndimage.binary_erosion(support, iterations=2, border_value=0)
        along_x = (np.abs(gx) * core).sum() >= (np.abs(gy) * core).sum()
    elif direction in {"vertical", "horizontal"}:
        along_x = direction == "vertical"
    else:
        raise InputError("Choose auto, vertical or horizontal target direction.")
    tangent, distance = _coordinates(gx if along_x else gy, support, along_x)
    if len(distance) < 9:
        raise InputError("The edge needs to be visible in at least nine scan lines.")
    slope, intercept, selected = _line(tangent, distance)
    if abs(slope) > 1.0 or selected.sum() < 9:
        raise InputError("Crop to one edge close to the selected direction.")
    noise = float(np.sqrt(np.mean((distance[selected] - slope * tangent[selected] - intercept) ** 2)))
    scale = np.sqrt(1 + slope**2)
    low = float(np.median(tangent[selected]))
    position = slope * low + intercept
    if along_x:
        return Edge(1 / scale, -slope / scale, selection.x + position, selection.y + low, noise, int(selected.sum()))
    return Edge(-slope / scale, 1 / scale, selection.x + low, selection.y + position, noise, int(selected.sum()))


def _response(
    edge: Edge, luma: np.ndarray, valid: np.ndarray, area: Rect, radius: int, subdivisions: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    difference = edge.offsets(area)
    bins = np.arange(-radius, radius + 1 / subdivisions, 1 / subdivisions)
    use = valid & (difference >= bins[0]) & (difference < bins[-1])
    if not use.any():
        raise InputError("The fitted edge has no supported intensities inside the aperture.")
    count, _ = np.histogram(difference[use], bins=bins)
    total, _ = np.histogram(difference[use], bins=bins, weights=luma[use].astype(float))
    med = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    center = (bins[:-1] + bins[1:]) / 2
    return center, med, count


def _transfer(x: np.ndarray, response: np.ndarray, count: np.ndarray) -> tuple[dict, list[dict]]:
    good = count > 0
    if good.sum() < len(good) * .48:
        return {"usable": False, "reason": "The edge did not sample enough subpixel bins."}, []
    x, response, good = x.copy(), response.copy(), good.copy()
    # Interpolation only fills internal holes. Extrapolated endpoints could invent a sharp response.
    first, last = np.flatnonzero(good)[[0, -1]]
    x, response, good = x[first:last + 1], response[first:last + 1], good[first:last + 1]
    response[~good] = np.interp(x[~good], x[good], response[good])
    luminance_range = float(np.median(response[-5:]) - np.median(response[:5]))
    if abs(luminance_range) < .08:
        return {"usable": False, "reason": "The edge contrast is below 0.08."}, []
    step = float(x[1] - x[0])
    lsf = np.gradient(response) * signal.windows.hamming(len(response))
    padding = max(256, 2 ** int(np.ceil(np.log2(len(lsf) * 4))))
    frequency = np.fft.rfftfreq(padding, d=step)
    mtf = np.abs(np.fft.rfft(lsf, n=padding))
    if mtf[0] < 1e-5:
        return {"usable": False, "reason": "The edge spread is not monotonically distinguishable."}, []
    mtf /= mtf[0]
    use = frequency <= .5 + 1e-7
    frequency, mtf = frequency[use], mtf[use]
    hits = np.flatnonzero(mtf <= .5)
    mtf50 = None
    if len(hits) and hits[0] > 0:
        hi = hits[0]
        mtf50 = float(np.interp(.5, [mtf[hi], mtf[hi - 1]], [frequency[hi], frequency[hi - 1]]))
    return (
        {"usable": True, "edge_contrast": abs(luminance_range),
         "mtf50_cycles_per_px": round(mtf50, 7) if mtf50 is not None else None,
         "nyquist_mtf": round(float(mtf[-1]), 6)},
        [{"cycles_per_px": round(float(f), 7), "mtf": round(float(v), 7)}
         for f, v in zip(frequency, mtf, strict=True)],
    )


def analyze(
    plane: Original, photo: Original, field: Rect, direction: str, radius: int, subpixels: int,
) -> Reading:
    detail_limit(field, "edge-target analysis")
    rgb, support = aligned(photo.frame, photo.placement, field)
    support &= plane.frame.valid[field.slices]
    luma = rgb @ LUMA / 255
    edge = edge_fit(luma, support, field, direction)
    x, intensity, count = _response(edge, luma, support, field, radius, subpixels)
    transfer, mtf = _transfer(x, intensity, count)
    result = Reading("edge-target", "Edge target and detail transfer")
    result.include(plane, photo)
    result.fields = {
        "photo": photo.name,
        "angle_deg": photo.angle,
        "fitted_edge": {"x": edge.x, "y": edge.y, "normal": [edge.axis_x, edge.axis_y]},
        "model_residual_px": round(edge.model_spread, 7),
        "anchors": edge.anchors, "subdivisions": subpixels,
        "supported_intensity_bins": int((count > 0).sum()),
        "transfer": transfer, "frequency_table": mtf,
    }
    result.rows = [
        {"offset_px": round(float(px), 5), "luma": round(float(v), 6) if present else None,
         "samples": int(present)}
        for px, v, present in zip(x, intensity, count, strict=True)
    ]
    result.fields["chart"] = {
        "label": "Signed offset from edge (px)",
        "points": [{"x": row["offset_px"], "y": row["luma"]} for row in result.rows],
    }
    width = min(field.w, field.h) * .35
    start = edge.x - edge.axis_y * width, edge.y + edge.axis_x * width
    end = edge.x + edge.axis_y * width, edge.y - edge.axis_x * width
    result.marks = [outline(field, "Edge target"), segment(start, end, "Fitted edge")]
    result.scope = {"source_id": plane.id, "field": field.as_dict()}
    result.hints.append("This image-space response uses a single visible chart edge. Native print resolution requires calibrated capture scale.")
    return result


def sweep(
    plane: Original, photos: list[Original], area: Rect, direction: str, radius: int, subpixels: int,
) -> Reading:
    result = Reading("detail-sweep", "View-to-view detail transfer")
    result.include(plane, *photos)
    result.marks = [outline(area, "Edge target")]
    for photo in sorted(photos, key=lambda photo: (photo.angle, photo.id)):
        evidence = {"photo": photo.name, "angle_deg": photo.angle, "source_id": photo.id}
        try:
            reading = analyze(plane, photo, area, direction, radius, subpixels)
        except InputError as exc:
            result.rows.append({**evidence, "usable": False, "reason": str(exc)})
            continue
        transfer = reading.fields["transfer"]
        result.rows.append({
            **evidence, **transfer,
            "edge_model_residual_px": reading.fields["model_residual_px"],
        })
    valid = [row["mtf50_cycles_per_px"] for row in result.rows if row.get("mtf50_cycles_per_px") is not None]
    result.fields = {
        "far_median_near_mtf50": quantiles(np.asarray(valid), (0., .5, 1.)),
        "photos_with_measurable_mtf50": len(valid),
        "photos": len(photos),
        "chart": {"points": [{"x": row["angle_deg"], "y": row.get("mtf50_cycles_per_px")} for row in result.rows]},
    }
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    return result
