"""Oriented image decoding, image-space primitives, and explicit pixel support."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
from math import hypot, isfinite
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 17 * 1024 * 1024
MAX_PIXELS = 4_200_000
MAX_DIMENSION = 4_000
MIN_DIMENSION = 16
ALLOWED_FORMATS = {"PNG", "JPEG", "TIFF", "WEBP", "BMP"}
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


class InputError(ValueError):
    """An operator supplied an unavailable or malformed reading input."""


def number(value: Any, label: str, low: float, high: float) -> float:
    if isinstance(value, bool):
        raise InputError(f"{label} must be a number.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError(f"{label} must be a number.") from exc
    if not isfinite(result) or not low <= result <= high:
        raise InputError(f"{label} must be between {low:g} and {high:g}.")
    return result


def integer(value: Any, label: str, low: int, high: int) -> int:
    numeric = number(value, label, low, high)
    if numeric != int(numeric):
        raise InputError(f"{label} must be a whole number.")
    return int(numeric)


def label(value: Any, fallback: str, limit: int = 80) -> str:
    if value is None:
        return fallback
    if not isinstance(value, str):
        raise InputError("A label must be text.")
    stripped = " ".join(value.split())
    if len(stripped) > limit:
        raise InputError(f"Use at most {limit} characters.")
    return stripped or fallback


def elements(value: Any, name: str, minimum: int, maximum: int) -> list:
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise InputError(f"{name} needs between {minimum} and {maximum} values.")
    return value


def point(value: Any, name: str = "point") -> tuple[float, float]:
    pair = elements(value, name, 2, 2)
    return (
        number(pair[0], f"{name} x", -32_000, 32_000),
        number(pair[1], f"{name} y", -32_000, 32_000),
    )


@dataclass(frozen=True, slots=True)
class Rect:
    """An image rectangle using inclusive left/top and exclusive right/bottom."""

    x: int
    y: int
    w: int
    h: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def slices(self) -> tuple[slice, slice]:
        return slice(self.y, self.bottom), slice(self.x, self.right)

    @property
    def center(self) -> tuple[float, float]:
        return self.x + (self.w - 1) / 2, self.y + (self.h - 1) / 2

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x <= self.right - 1 and self.y <= y <= self.bottom - 1

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

    def intersection(self, other: Rect) -> Rect | None:
        left = max(self.x, other.x)
        top = max(self.y, other.y)
        right = min(self.right, other.right)
        bottom = min(self.bottom, other.bottom)
        if right <= left or bottom <= top:
            return None
        return Rect(left, top, right - left, bottom - top)

    def support(self, width: int, height: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=bool)
        mask[self.slices] = True
        return mask


def rect(value: Any, width: int, height: int, name: str = "field", minimum: int = 1) -> Rect:
    if value is None or value == {}:
        return Rect(0, 0, width, height)
    if not isinstance(value, dict):
        raise InputError(f"Mark a rectangle for {name}.")
    x = integer(value.get("x"), f"{name} left", 0, width - 1)
    y = integer(value.get("y"), f"{name} top", 0, height - 1)
    w = integer(value.get("w"), f"{name} width", minimum, width)
    h = integer(value.get("h"), f"{name} height", minimum, height)
    if x + w > width or y + h > height:
        raise InputError(f"The {name} rectangle extends outside the image.")
    return Rect(x, y, w, h)


@dataclass(frozen=True, slots=True)
class Frame:
    """The original oriented pixel grid encoded as RGBA8."""

    rgba: np.ndarray
    format: str
    mode: str

    @property
    def width(self) -> int:
        return self.rgba.shape[1]

    @property
    def height(self) -> int:
        return self.rgba.shape[0]

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    @property
    def rgb(self) -> np.ndarray:
        return self.rgba[:, :, :3]

    @property
    def valid(self) -> np.ndarray:
        return self.rgba[:, :, 3] == 255

    def field(self, area: Rect) -> Frame:
        return Frame(self.rgba[area.slices], self.format, self.mode)

    def luminance(self, *, linear: bool = False) -> np.ndarray:
        rgb = self.rgb.astype(np.float32) / 255.0
        if linear:
            rgb = srgb_to_linear(rgb)
        return rgb @ LUMA


def valid_dimensions(w: int, h: int) -> None:
    if min(w, h) < MIN_DIMENSION:
        raise InputError(f"Images need at least {MIN_DIMENSION} pixels on each side.")
    if max(w, h) > MAX_DIMENSION or w * h > MAX_PIXELS:
        raise InputError("Use images up to 4,000 pixels on a side and 4.2 million pixels total.")


def decode(data: bytes) -> Frame:
    if not data or len(data) > MAX_BYTES:
        raise InputError("Use a nonempty original of at most 17 MiB.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in ALLOWED_FORMATS or getattr(image, "n_frames", 1) != 1:
                raise InputError("Use a single-frame PNG, JPEG, TIFF, WebP or BMP.")
            valid_dimensions(*image.size)
            original_format = image.format
            original_mode = image.mode
            oriented = ImageOps.exif_transpose(image)
            rgba = np.array(oriented.convert("RGBA"), dtype=np.uint8, copy=True)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise InputError("The image file could not be opened.") from exc
    return Frame(rgba, original_format, original_mode)


def to_png(pixels: np.ndarray) -> bytes:
    if pixels.dtype != np.uint8:
        raise ValueError("PNG pixels must be uint8")
    result = BytesIO()
    Image.fromarray(pixels).save(result, format="PNG", compress_level=4)
    return result.getvalue()


def gray_png(values: np.ndarray, support: np.ndarray, low: float = 0, high: float = 1) -> bytes:
    scale = max(high - low, 1e-8)
    safe = np.where(support & np.isfinite(values), values, low)
    tone = np.rint(np.clip((safe - low) / scale, 0.0, 1.0) * 255).astype(np.uint8)
    output = np.repeat(tone[:, :, None], 4, axis=2)
    output[:, :, 3] = np.asarray(support, dtype=np.uint8) * 255
    return to_png(output)


def rgba_values(rgb: np.ndarray, valid: np.ndarray) -> np.ndarray:
    colors = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return np.dstack((colors, valid.astype(np.uint8) * 255))


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)


def line_steps(
    a: tuple[float, float],
    b: tuple[float, float],
    max_points: int = 2500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    distance = hypot(b[0] - a[0], b[1] - a[1])
    if distance < 1:
        raise InputError("Mark a line at least one pixel long.")
    length = min(max_points, int(distance) + 1)
    t = np.linspace(0, 1, length)
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, t * distance


def quantiles(values: np.ndarray, probs: tuple[float, ...] = (0.1, 0.5, 0.9)) -> list[float | None]:
    values = np.asarray(values)
    clean = values[np.isfinite(values)]
    if clean.size == 0:
        return [None for _ in probs]
    return [round(float(value), 6) for value in np.quantile(clean, probs)]


def angular_number(value: Any, name: str = "angle") -> float:
    return round(number(value, name, -85, 85), 4)



def dot(x: float, y: float, name: str = "", tone: str = "teal") -> dict:
    return {"kind": "point", "x": x, "y": y, "label": name, "tone": tone}


def outline(area: Rect, name: str = "", tone: str = "teal") -> dict:
    return {"kind": "rect", **area.as_dict(), "label": name, "tone": tone}


def segment(
    start: tuple[float, float],
    end: tuple[float, float],
    name: str = "",
    tone: str = "teal",
) -> dict:
    return {"kind": "line", "start": list(start), "end": list(end), "label": name, "tone": tone}


def describe_support(mask: np.ndarray) -> dict:
    count = int(mask.sum())
    ys, xs = np.nonzero(mask)
    bounds = None
    if count:
        bounds = Rect(
            int(xs.min()), int(ys.min()),
            int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1),
        ).as_dict()
    return {
        "supported_pixels": count,
        "total_pixels": int(mask.size),
        "fraction": round(count / mask.size, 8),
        "bounds": bounds,
    }
