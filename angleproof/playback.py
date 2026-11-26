"""Nondestructive proof contact sheets and aligned angular blink cards."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .coverage import stack_limit
from .geometry import aligned
from .imaging import InputError, Rect, integer, number, outline, rgba_values, to_png
from .library import Original, Reading


@dataclass(frozen=True, slots=True)
class Tile:
    capture: Original
    pixels: np.ndarray
    support: np.ndarray
    duration_ms: int


@dataclass(frozen=True, slots=True)
class Layout:
    width: int
    columns: int
    margin: int
    show_grid: bool
    bg: str

    @classmethod
    def read(cls, options: dict) -> Layout:
        shade = options.get("sheet_bg", "paper")
        if shade not in {"paper", "charcoal"}:
            raise InputError("Choose paper-white or charcoal contact sheet background.")
        return cls(
            integer(options.get("tile_width", 220), "tile width", 96, 520),
            integer(options.get("columns", 4), "contact columns", 1, 8),
            12, bool(options.get("show_grid", False)), shade,
        )

    @property
    def background(self) -> tuple[int, int, int]:
        return (239, 235, 224) if self.bg == "paper" else (35, 46, 47)

    @property
    def ink(self) -> tuple[int, int, int]:
        return (26, 42, 42) if self.bg == "paper" else (241, 237, 229)


def _timing(photos: list[Original], options: dict) -> list[int]:
    standard = integer(options.get("duration_ms", 400), "duration per view", 60, 3_000)
    if not options.get("respect_angles", True):
        return [standard] * len(photos)
    angles = np.array([item.angle for item in photos])
    spacing = np.abs(np.diff(angles))
    nonzero = spacing[spacing > .01]
    if len(nonzero) == 0:
        return [standard] * len(photos)
    reference = float(np.median(nonzero))
    output = np.rint(np.clip(spacing / reference * standard, 60, 3_000)).astype(int).tolist()
    output.append(standard)
    return output


def prepare(plane: Original, views: list[Original], area: Rect, options: dict) -> list[Tile]:
    if not 2 <= len(views) <= 24:
        raise InputError("Choose between 2 and 24 capture photographs.")
    if not all(item.angle is not None for item in views):
        raise InputError("Only capture photographs can be played in an angle proof.")
    stack_limit(area, len(views))
    resorted = sorted(views, key=lambda item: (item.angle, item.id), reverse=bool(options.get("backward")))
    timing = _timing(resorted, options)
    base = plane.frame.valid[area.slices]
    levels = []
    for step, item in enumerate(resorted):
        rgb, supported = aligned(item.frame, item.placement, area)
        supported &= base
        levels.append(Tile(item, rgba_values(rgb, supported), supported, timing[step]))
    return levels


def _checker(width: int, height: int, dark: tuple[int, ...], light: tuple[int, ...]) -> Image.Image:
    y, x = np.ogrid[:height, :width]
    pattern = (x // 9 + y // 9) % 2
    rgba = np.array([dark, light], dtype=np.uint8)[pattern]
    return Image.fromarray(rgba, mode="RGB")


def _scaled(values: np.ndarray, width: int, height: int, shade: str) -> Image.Image:
    if shade == "paper":
        first, second = (221, 224, 217), (241, 241, 235)
    else:
        first, second = (45, 58, 57), (73, 88, 88)
    background = _checker(width, height, first, second)
    original = Image.fromarray(values)
    original.thumbnail((width, height), Image.Resampling.LANCZOS)
    pos = (width - original.width) // 2, (height - original.height) // 2
    background.paste(original, pos, original.getchannel("A"))
    return background


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _grid(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int) -> None:
    for d in [.25, .5, .75]:
        x, y = round(x0 + w * d), round(y0 + h * d)
        draw.line((x, y0, x, y0 + h - 1), fill=(164, 75, 44), width=1)
        draw.line((x0, y, x0 + w - 1, y), fill=(164, 75, 44), width=1)


def _thumbnail_rows(tiles: list[Tile], width: int, height: int, layout: Layout) -> tuple[list[dict], Image.Image]:
    columns = min(layout.columns, len(tiles))
    line_count = ceil(len(tiles) / columns)
    sheet_width = columns * (width + layout.margin) + layout.margin
    sheet_height = line_count * (height + 34 + layout.margin) + 42
    if sheet_width * sheet_height > 10_000_000:
        raise InputError("Use fewer columns, a shorter crop or smaller tiles.")
    sheet = Image.new("RGB", (sheet_width, sheet_height), color=layout.background)
    draw = ImageDraw.Draw(sheet)
    draw.text((layout.margin, 8), "Angular inspection contact sheet", font=_font(15), fill=layout.ink)
    rows = []
    for index, item in enumerate(tiles):
        row, col = divmod(index, columns)
        x, y = layout.margin + col * (width + layout.margin), 34 + row * (height + 34 + layout.margin)
        sheet.paste(_scaled(item.pixels, width, height, layout.bg), (x, y))
        draw.rectangle((x - 1, y - 1, x + width, y + height), outline=layout.ink, width=1)
        active = int(item.support.sum())
        fraction = active / item.support.size
        angle = f"{item.capture.angle:+g} deg"
        draw.text((x, y + height + 6), angle, font=_font(13), fill=layout.ink)
        sized = min(36, width // 6)
        text = item.capture.name
        if len(text) > sized:
            text = text[:sized - 1] + "…"
        draw.text((x, y + height + 20), text, font=_font(10), fill=layout.ink)
        if layout.show_grid:
            _grid(draw, x, y, width, height)
        rows.append({
            "tile": index + 1, "angle_deg": item.capture.angle, "photo": item.capture.name,
            "source_id": item.capture.id, "opaque_fraction": round(fraction, 6),
            "x": x, "y": y, "width": width, "height": height,
        })
    return rows, sheet


def contact(
    plane: Original, captures: list[Original], area: Rect, options: dict,
) -> Reading:
    tiles = prepare(plane, captures, area, options)
    layout = Layout.read(options)
    width = layout.width
    h = max(12, round(width * area.h / area.w))
    if h > 920:
        raise InputError("Use a less tall crop or reduce the tile width.")
    table, sheet = _thumbnail_rows(tiles, width, h, layout)
    result = Reading("contact", "Aligned capture contact sheet", rows=table)
    result.include(plane, *captures)
    result.fields = {"columns": min(layout.columns, len(tiles)), "tiles": len(tiles), "output_size": list(sheet.size)}
    result.marks = [outline(area, "Contact crop")]
    result.files["angle-contact-sheet.png"] = to_png(np.array(sheet))
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    result.hints.append("Photographs use the same placed field. A checker means the original does not cover the printed position.")
    return result


def _blend(start: Tile, end: Tile, width: int, height: int, sections: int, background: str) -> list[Image.Image]:
    images = []
    common = start.support & end.support
    first = start.pixels[:, :, :3].astype(np.float32)
    last = end.pixels[:, :, :3].astype(np.float32)
    for portion in np.linspace(0, 1, sections + 2)[1:-1]:
        values = first * (1 - portion) + last * portion
        images.append(_scaled(rgba_values(values, common), width, height, background))
    return images


def _caption(frame: Image.Image, angle: str, sequence: str, size: int) -> Image.Image:
    base = Image.new("RGB", (frame.width, frame.height + 31), color=(28, 37, 42))
    base.paste(frame, (0, 0))
    draw = ImageDraw.Draw(base)
    draw.text((8, frame.height + 7), angle, font=_font(13), fill=(251, 246, 236))
    draw.text((frame.width - size, frame.height + 8), sequence, font=_font(10), fill=(251, 246, 236))
    return base


def blink(plane: Original, captures: list[Original], area: Rect, options: dict) -> Reading:
    tiles = prepare(plane, captures, area, options)
    width = integer(options.get("blink_width", 450), "blink width", 160, 920)
    height = max(25, round(width * area.h / area.w))
    if height > 900:
        raise InputError("Reduce the blink width or use a wider crop.")
    transitions = integer(options.get("blends", 0), "preview dissolve frames", 0, 3)
    if (width * (height + 31)) * len(tiles) * (1 + transitions) > 17_000_000:
        raise InputError("Use a smaller blink image, fewer photos or fewer transition frames.")
    background = Layout.read(options).bg
    frames = []
    timing = []
    report = []
    for index, tile in enumerate(tiles):
        first = _scaled(tile.pixels, width, height, background)
        frames.append(_caption(first, f"{tile.capture.angle:+g} deg", tile.capture.name[:21], 135))
        timing.append(tile.duration_ms)
        report.append({
            "frame": len(frames), "exposure": tile.capture.name,
            "source_id": tile.capture.id, "angle_deg": tile.capture.angle,
            "duration_ms": tile.duration_ms, "coverage": round(float(tile.support.mean()), 6),
        })
        if index + 1 >= len(tiles) or not transitions:
            continue
        other = tiles[index + 1]
        for inter in _blend(tile, other, width, height, transitions, background):
            frame = _caption(inter, "Dissolve preview", "not a capture", 115)
            frames.append(frame)
            timing.append(90)
    storage = BytesIO()
    frames[0].save(storage, "PNG", save_all=True, append_images=frames[1:], duration=timing,
                   loop=0, disposal=0, blend=0, compress_level=4)
    result = Reading("blink", "Angle comparison blink proof", rows=report)
    result.include(plane, *captures)
    result.fields = {
        "frame_count": len(frames), "capture_frames": len(tiles),
        "cycle_ms": sum(timing), "synthetic_transition_frames": len(frames) - len(tiles),
        "width": width, "height": height + 31,
    }
    result.marks = [outline(area, "Blink crop")]
    result.files["angle-blink.png"] = storage.getvalue()
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    result.hints.append("The optional dissolve is labeled for visual review. It does not enter angle measurements.")
    return result
