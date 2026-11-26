"""Regenerate AngleProof's synthetic practice originals."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[1] / "examples"
ROOT.mkdir(exist_ok=True)
W, H = 600, 380
Y, X = np.ogrid[:H, :W]
gray = (.13, .29, .46, .65, .83)
FONT = ImageFont.load_default(size=16)
TINY = ImageFont.load_default(size=11)
NAMES = ("Citrine", "Verdigris", "Mulberry")
COLORS = ((213, 157, 58), (49, 146, 118), (170, 69, 99))
DARK = ((68, 50, 40), (27, 60, 53), (71, 27, 58))


def font(size):
    return ImageFont.load_default(size=size)


def borders(draw):
    draw.rectangle((18, 18, 581, 362), width=1, outline=(90, 100, 91))
    for x, y in ((18, 18), (581, 18), (18, 362), (581, 362)):
        draw.line((x - 6, y, x + 6, y), fill=(33, 52, 52))
        draw.line((x, y - 6, x, y + 6), fill=(33, 52, 52))


def artwork(i: int) -> np.ndarray:
    tint = COLORS[i]
    dark = DARK[i]
    img = Image.new("RGB", (W, H), (229, 222, 197))
    draw = ImageDraw.Draw(img)
    borders(draw)
    draw.rounded_rectangle((32, 43, 313, 247), radius=8, fill=dark)
    draw.text((46, 57), "ANGLEPROOF    /    COLOR TRIAL", font=TINY, fill=(230, 222, 195))
    draw.line((46, 80, 297, 80), width=1, fill=(201, 188, 155))
    for ring in range(8):
        cx = 164 + (i - 1) * 22
        y_off = (i - 1) * ring * 2
        extent = 18 + ring * 8
        draw.ellipse((cx - extent, 155 - extent + y_off, cx + extent, 155 + extent + y_off),
                     outline=tint, width=2 if ring % 3 else 4)
    for k in range(17):
        xpos = 58 + 14 * k
        draw.line((xpos, 199, xpos + 22, 106), fill=tuple((a * 3 + b) // 4 for a, b in zip(dark, tint)))
    draw.text((48, 210), NAMES[i], font=font(22), fill=(252, 240, 209))
    draw.text((255, 219), f"V–{i+1:02}", font=FONT, fill=(245, 233, 209))
    draw.rounded_rectangle((343, 149, 565, 226), radius=6, fill=tint)
    draw.text((355, 151), "ANGLE TARGET", font=FONT, fill=dark)
    for j in range(9):
        draw.rectangle((357 + j * 22, 180, 358 + j * 22 + (j % 4), 214), fill=dark)
    v1, v2 = ((213, 36), (100, 100), (37, 215))[i]
    draw.rectangle((47, 276, 117, 333), fill=(v1,) * 3)
    draw.rectangle((132, 276, 202, 333), fill=(v2,) * 3)
    draw.text((47, 340), "A / contrast", font=TINY, fill=dark)
    draw.text((132, 340), "B / contrast", font=TINY, fill=dark)
    for step, level in enumerate(gray):
        left = 307 + step * 47
        flat = round(level * 255)
        draw.rectangle((left, 278, left + 46, 321), fill=(flat,) * 3)
        draw.text((left + 9, 329), str(step + 1), font=TINY, fill=dark)
    draw.line((37, 260, 564, 260), width=1, fill=(105, 113, 98))
    draw.rectangle((337, 34, 570, 127), outline=dark)
    rgb = np.array(img, dtype=float)
    softness = 1.0 + i * .45
    synthetic_edge = ((.17 + .65 * (.5 + .5 * erf((X - 448 - .13 * (Y - 78)) / softness))) * 255)
    rgb[36:126, 339:568] = synthetic_edge[36:126, 339:568, None]
    return rgb


def save(name: str, colors: np.ndarray, alpha: np.ndarray | None = None) -> str:
    values = np.rint(np.clip(colors, 0, 255)).astype(np.uint8)
    if alpha is not None:
        values = np.dstack((values, alpha.astype(np.uint8) * 255))
    output = f"{name}.png"
    Image.fromarray(values).save(ROOT / output, optimize=False, compress_level=4)
    return output


def roll(frame: np.ndarray, dx: int, dy: int) -> tuple[np.ndarray, np.ndarray]:
    shifted = np.roll(frame, (dy, dx), (0, 1))
    supported = (X >= max(dx, 0)) & (X < min(W + dx, W)) & (Y >= max(dy, 0)) & (Y < min(H + dy, H))
    return shifted, supported


def make():
    artworks = [artwork(i) for i in range(3)]
    sample_files = []
    x_reg = [40, 79, 138, 190, 252, 319, 368, 466, 507]
    target = artworks[1].copy()
    sample_files.append({"key": "board", "role": "target", "name": "Control card", "file": save("target", target)})
    for i, rgb in enumerate(artworks):
        sample_files.append({
            "key": f"ref{i + 1}", "role": "reference", "name": f"{NAMES[i]} artwork",
            "file": save(f"artwork-{i + 1}", rgb),
        })
    phase = ((X - .12 * Y - 2.75) / 11.7) % 1
    color = np.stack(artworks, axis=0)
    map_rows = np.clip((phase * 3).astype(int), 0, 2)
    lines = color[map_rows, Y, X]
    screen = 178 + 52 * np.cos(2 * np.pi * phase) + 7 * np.cos(4 * np.pi * phase)
    scan = lines * .33 + screen[..., None] * .67
    scan += 7 * np.sin(X / 83)[..., None]
    lens_ok = np.ones((H, W), dtype=bool)
    lens_ok[128:173, 61:125] = False
    lens_ok[207:240, 411:478] = False
    sample_files.append({
        "key": "scan", "role": "scan", "name": "11.7 px inspection scan", "file": save("film-scan", scan, lens_ok),
    })
    angles = [-24, -18, -12, -6, 0, 6, 6, 12, 18, 24]
    weights = [
        [.89, .09, .02], [.92, .065, .015], [.84, .13, .03], [.56, .38, .06], [.24, .65, .11],
        [.14, .57, .29], [.15, .56, .29], [.065, .235, .7], [.035, .065, .9], [.08, .12, .8],
    ]
    rng = np.random.default_rng(1024)
    for index, (angle, weights_i) in enumerate(zip(angles, weights, strict=True)):
        blend = np.sum(color * np.array(weights_i)[:, None, None, None], axis=0)
        taper = .96 + angle / 310 + .036 * np.sin(X / 104) + .017 * np.cos(Y / 62)
        delta = np.array([2 + angle / 6, -1, 1.2 - angle / 5])
        blend = blend * taper[..., None] + delta + rng.normal(0, 1.1, (H, W, 1))
        shape = ((X - (56 + (angle + 24) * 9)) / 51)**2 + ((Y - 190) / 12)**2
        glare = np.maximum(0, 1 - shape)**2 * (59 if angle == 6 else 26)
        blend += glare[..., None]
        pattern = np.zeros((H, W))
        for number, x in enumerate(x_reg):
            bump = np.exp(-.5 * (((X - x) / 3) ** 2 + ((Y - 251 - number * .3) / 2) ** 2))
            pattern += bump
        blend -= pattern[..., None] * 28.
        dx, dy = index % 4 - 2, index % 3 - 1
        capture, found = roll(blend, dx, dy)
        if angle == 12:
            found[287:325, 151:164] = False
        sample_files.append({
            "key": f"angle{index}", "role": "photo", "name": f"Capture {angle:+}°" + (" / repeat" if index == 6 else ""),
            "angle": angle, "file": save(f"capture-{index:02d}", capture, found),
            "placement": {"kind": "shift", "matrix": [[1, 0, dx], [0, 1, dy], [0, 0, 1]]},
        })
    flat = np.empty((H, W, 3), float)
    flat.fill(215.)
    flat += 13. * np.sin((X + Y) / 205)[..., None] + np.array([.5, -4, 3])
    blacks = np.broadcast_to(np.array([21, 18, 24]), flat.shape).copy().astype(float)
    blacks += rng.normal(0, 1.2, (H, W, 1))
    sample_files.extend([
        {"key": "flat", "role": "flat", "name": "Flat control", "file": save("flat", flat)},
        {"key": "black", "role": "black", "name": "Black control", "file": save("black", blacks)},
    ])
    Image.fromarray(target.astype(np.uint8)).resize((360, 228)).save(ROOT / "sample.png")
    config = {
        "prism-carousel": {
            "title": "Prism carousel", "note": "Synthetic practice originals: three artworks, an inspection scan, and ten angled captures.",
            "active": "board", "thumbnail": "sample.png", "images": sample_files,
            "settings": {
                "lens": {"pitch": 11.7, "offset": 2.75, "slope": .12},
                "calibration": {"span_mm": 25, "length_px": 112.5, "px_per_mm": 4.5,
                                "start": [51, 260], "end": [163.5, 260]},
                "field": {"rect": {"x": 25, "y": 33, "w": 550, "h": 317}},
            },
        },
    }
    (ROOT / "index.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    make()
