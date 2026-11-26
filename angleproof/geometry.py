"""Observation-plane registration and support-preserving sampling."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np

from .imaging import Frame, InputError, Rect, dot, elements, number, point, rgba_values, segment

_DENOM_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class Placement:
    matrix: np.ndarray
    kind: str
    reference: tuple[tuple[float, float], ...] = ()
    positions: tuple[tuple[float, float], ...] = ()
    residuals: tuple[float, ...] = ()

    @classmethod
    def identity(cls) -> Placement:
        return cls(np.eye(3), "identity")

    def as_dict(self) -> dict:
        return {
            "matrix": self.matrix.tolist(),
            "kind": self.kind,
            "reference": [list(item) for item in self.reference],
            "positions": [list(item) for item in self.positions],
            "residuals": list(self.residuals),
        }

    @classmethod
    def from_record(cls, value: dict | None) -> Placement:
        if not value:
            return cls.identity()
        return cls(
            np.asarray(value["matrix"], dtype=np.float64),
            value["kind"],
            tuple(tuple(entry) for entry in value.get("reference", [])),
            tuple(tuple(entry) for entry in value.get("positions", [])),
            tuple(value.get("residuals", [])),
        )

    def invert(self) -> Placement:
        return Placement(np.linalg.inv(self.matrix), self.kind, self.positions, self.reference)

    def xy(
        self, x: np.ndarray | float, y: np.ndarray | float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = self.matrix
        denominator = m[2, 0] * x + m[2, 1] * y + m[2, 2]
        good = np.isfinite(denominator) & (abs(denominator) > _DENOM_EPS)
        safe = np.where(good, denominator, 1)
        px = (m[0, 0] * x + m[0, 1] * y + m[0, 2]) / safe
        py = (m[1, 0] * x + m[1, 1] * y + m[1, 2]) / safe
        good &= np.isfinite(px) & np.isfinite(py)
        return px, py, good


def _points(items: object, name: str, minimum: int) -> tuple[tuple[float, float], ...]:
    pair = elements(items, name, minimum, 12)
    parsed = tuple(point(value, f"{name} point {index + 1}") for index, value in enumerate(pair))
    if len(set(parsed)) != len(parsed):
        raise InputError(f"Every {name} marker must have a different position.")
    return parsed


def _normalized(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centroid = points.mean(axis=0)
    distances = np.linalg.norm(points - centroid, axis=1)
    mean = distances.mean()
    if mean < 1:
        raise InputError("Spread placement markers over the visible artwork.")
    s = np.sqrt(2) / mean
    change = np.array([[s, 0, -s * centroid[0]], [0, s, -s * centroid[1]], [0, 0, 1]])
    samples = np.column_stack((points, np.ones(len(points)))) @ change.T
    return samples[:, :2], change


def _affine(coords: np.ndarray, dest: np.ndarray) -> np.ndarray:
    cells = np.column_stack((coords, np.ones(len(coords))))
    fit, _, rank, _ = np.linalg.lstsq(cells, dest, rcond=None)
    if rank < 3:
        raise InputError("Affine placement needs non-collinear marks.")
    return np.vstack((fit.T, np.array([0., 0., 1.])))


def _projective(coords: np.ndarray, dest: np.ndarray) -> np.ndarray:
    src, src_change = _normalized(coords)
    dst, dst_change = _normalized(dest)
    design = []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        design.append([x, y, 1, 0, 0, 0, -x * u, -y * u, -u])
        design.append([0, 0, 0, x, y, 1, -x * v, -y * v, -v])
    if np.linalg.matrix_rank(design, tol=1e-9) < 8:
        raise InputError("Perspective placement needs four or more well-spread marks.")
    _, _, vectors = np.linalg.svd(design, full_matrices=True)
    transform = np.linalg.inv(dst_change) @ vectors[-1].reshape(3, 3) @ src_change
    if abs(transform[2, 2]) < _DENOM_EPS:
        raise InputError("Placement has a pole too close to the image origin.")
    return transform / transform[2, 2]


def shift(dx: object, dy: object) -> Placement:
    x = number(dx, "horizontal shift", -4_000, 4_000)
    y = number(dy, "vertical shift", -4_000, 4_000)
    return Placement(np.array([[1, 0, x], [0, 1, y], [0, 0, 1]]), "shift")


def verify_plane(mapping: Placement, width: int, height: int) -> None:
    # A projective pole cannot pass through a valid source rectangle.
    xs = np.array([0, width - 1, width - 1, 0])
    ys = np.array([0, 0, height - 1, height - 1])
    row = mapping.matrix[2]
    terms = row[0] * xs + row[1] * ys + row[2]
    if np.any(abs(terms) < _DENOM_EPS) or np.sign(terms).min() != np.sign(terms).max():
        raise InputError("The perspective fold crosses the reference image.")
    if not np.isfinite(mapping.matrix).all() or abs(np.linalg.det(mapping.matrix)) < 1e-8:
        raise InputError("The placement has collapsed the image.")


def fit(
    method: str,
    ref_records: object,
    photo_records: object,
    ref_size: tuple[int, int],
    photo_size: tuple[int, int],
) -> Placement:
    if method not in {"shift", "affine", "perspective"}:
        raise InputError("Choose shift, affine or perspective placement.")
    minimum = {"shift": 1, "affine": 3, "perspective": 4}[method]
    source = _points(ref_records, "reference", minimum)
    target = _points(photo_records, "photograph", minimum)
    if len(source) != len(target):
        raise InputError("Mark the same number of points in the reference and photo.")
    for points, size, title in ((source, ref_size, "reference"), (target, photo_size, "photograph")):
        if any(not (0 <= x < size[0] and 0 <= y < size[1]) for x, y in points):
            raise InputError(f"A {title} mark lies outside its original.")
    src = np.asarray(source)
    dst = np.asarray(target)
    if method == "shift":
        matrix = shift(*(dst - src).mean(axis=0)).matrix
    elif method == "affine":
        matrix = _affine(src, dst)
    else:
        matrix = _projective(src, dst)
    mapping = Placement(matrix, method)
    verify_plane(mapping, *ref_size)
    px, py, known = mapping.xy(src[:, 0], src[:, 1])
    if not known.all():
        raise InputError("Placement cannot map all the reference marks.")
    residual = np.hypot(px - dst[:, 0], py - dst[:, 1])
    return Placement(
        matrix, method, source, target, tuple(round(float(value), 5) for value in residual),
    )


def grids(area: Rect) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.ogrid[area.y:area.bottom, area.x:area.right]
    return x.astype(np.float64), y.astype(np.float64)


def nearest(
    values: np.ndarray,
    support: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    mapped: np.ndarray | bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = values.shape[:2]
    finite = np.isfinite(x) & np.isfinite(y)
    i = np.rint(np.clip(np.where(finite, x, 0), 0, w - 1)).astype(np.intp)
    j = np.rint(np.clip(np.where(finite, y, 0), 0, h - 1)).astype(np.intp)
    valid = mapped & finite & (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)
    valid &= support[j, i]
    return values[j, i], valid


def sample(
    values: np.ndarray,
    support: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    mapped: np.ndarray | bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = values.shape[:2]
    finite = np.isfinite(x) & np.isfinite(y)
    safe_x = np.clip(np.where(finite, x, 0), 0, w - 1)
    safe_y = np.clip(np.where(finite, y, 0), 0, h - 1)
    x0 = np.floor(safe_x).astype(np.intp)
    y0 = np.floor(safe_y).astype(np.intp)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx, fy = safe_x - x0, safe_y - y0
    taps = (
        (x0, y0, (1 - fx) * (1 - fy)),
        (x1, y0, fx * (1 - fy)),
        (x0, y1, (1 - fx) * fy),
        (x1, y1, fx * fy),
    )
    valid = mapped & finite & (x >= -1e-7) & (y >= -1e-7) & (x <= w - 1 + 1e-7) & (y <= h - 1 + 1e-7)
    shape = (*valid.shape, *values.shape[2:])
    output = np.zeros(shape, dtype=np.float32)
    for i, j, weight in taps:
        valid &= support[j, i] | (weight < 1e-8)
        output += values[j, i] * (weight[..., None] if values.ndim == 3 else weight)
    return output, valid


def aligned(frame: Frame, placement: Placement, area: Rect) -> tuple[np.ndarray, np.ndarray]:
    x, y = grids(area)
    px, py, good = placement.xy(x, y)
    return sample(frame.rgb, frame.valid, px, py, good)


def render_aligned(frame: Frame, placement: Placement, area: Rect) -> np.ndarray:
    rgb, support = aligned(frame, placement, area)
    return rgba_values(rgb, support)


def probe_registered(
    frame: Frame, placement: Placement, x: float, y: float,
) -> dict:
    px, py, valid = placement.xy(x, y)
    px, py = float(px), float(py)
    values, support = sample(frame.rgb, frame.valid, np.array(px), np.array(py), valid)
    displayed = [round(float(entry), 4) for entry in values] if bool(support) else None
    px_idx, py_idx = int(round(px)), int(round(py))
    nearest_rgba = None
    if bool(valid) and 0 <= px_idx < frame.width and 0 <= py_idx < frame.height:
        nearest_rgba = frame.rgba[py_idx, px_idx].tolist()
    return {
        "source_x": round(px, 5),
        "source_y": round(py, 5),
        "supported": bool(support),
        "registered_rgb": displayed,
        "nearest_original": nearest_rgba,
        "nearest_x": px_idx,
        "nearest_y": py_idx,
    }


def corner_trace(placement: Placement, source_size: tuple[int, int]) -> list[dict]:
    inv = placement.invert()
    w, h = source_size
    x, y, known = inv.xy(
        np.array([0, w - 1, w - 1, 0]),
        np.array([0, 0, h - 1, h - 1]),
    )
    if not known.all():
        return []
    outline = []
    for index in range(len(x)):
        after = (index + 1) % len(x)
        outline.append(
            segment((float(x[index]), float(y[index])), (float(x[after]), float(y[after])), "photo edge"),
        )
    return outline


def placement_rows(mapping: Placement) -> list[dict]:
    rows = []
    for index, (a, b, residual) in enumerate(
        zip(mapping.reference, mapping.positions, mapping.residuals, strict=True), 1,
    ):
        x, y, _ = mapping.xy(*a)
        rows.append({
            "point": index, "reference_x": a[0], "reference_y": a[1],
            "original_x": b[0], "original_y": b[1], "mapped_x": round(float(x), 4),
            "mapped_y": round(float(y), 4), "residual_px": residual,
        })
    return rows


def placement_marks(mapping: Placement) -> list[dict]:
    return [
        dot(x, y, f"{index + 1}: {mapping.residuals[index]:.2f}px")
        for index, (x, y) in enumerate(mapping.reference)
    ]


def scale_from_ruler(
    start: tuple[float, float], end: tuple[float, float], millimeters: object, width: int, height: int,
) -> dict:
    box = Rect(0, 0, width, height)
    if not box.contains(*start) or not box.contains(*end):
        raise InputError("Ruler marks must be inside the original.")
    pixels = hypot(end[0] - start[0], end[1] - start[1])
    if pixels < 4:
        raise InputError("Use a ruler span at least four pixels long.")
    mm = number(millimeters, "known span in mm", 0.1, 3000)
    return {
        "start": list(start), "end": list(end), "span_mm": mm,
        "length_px": round(pixels, 8), "px_per_mm": pixels / mm,
    }


def physical_distance(
    start: tuple[float, float], end: tuple[float, float], scale: dict | None,
) -> dict:
    pixels = hypot(end[0] - start[0], end[1] - start[1])
    reading = {"length_px": round(pixels, 4)}
    if scale is not None:
        reading["length_mm"] = round(pixels / scale["px_per_mm"], 5)
    return reading


def coverage_bounds(mask: np.ndarray, area: Rect) -> dict | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return Rect(
        int(xs.min()) + area.x, int(ys.min()) + area.y,
        int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1),
    ).as_dict()


def ruler_report(
    area: Rect,
    scale: dict | None,
    pitch_px: float | None = None,
) -> dict:
    report = {
        "width_px": area.w,
        "height_px": area.h,
        "width_mm": None,
        "height_mm": None,
        "lenses_per_inch": None,
    }
    if scale is not None:
        factor = 1 / scale["px_per_mm"]
        report["width_mm"] = round(area.w * factor, 4)
        report["height_mm"] = round(area.h * factor, 4)
        if pitch_px:
            report["lenses_per_inch"] = round(25.4 / (pitch_px * factor), 3)
    return report
