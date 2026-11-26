"""Physical proof sheets that preserve native lens spacing on download."""

from __future__ import annotations

from dataclasses import dataclass, replace
from io import BytesIO
from math import ceil, floor
from zlib import compress

import numpy as np
from PIL import Image

from .geometry import ruler_report
from .imaging import InputError, Rect, integer, number, outline, segment, to_png
from .interlace import ViewPlan, render_artwork
from .library import Original, Reading
from .optics import Lens

PT_PER_MM = 72.0 / 25.4
SHEETS = {
    "a4": (210, 297),
    "a3": (297, 420),
    "letter": (215.9, 279.4),
    "tabloid": (279.4, 431.8),
}


def points(mm: float) -> float:
    return mm * PT_PER_MM


def _pdf_real(value: float) -> str:
    return f"{value:.5f}".rstrip("0").rstrip(".") or "0"


class Pdf:
    """A small vector/image writer for downloadable physical evidence sheets."""

    def __init__(self) -> None:
        self.objects: list[bytes | None] = []

    def reserve(self) -> int:
        self.objects.append(None)
        return len(self.objects)

    def define(self, identity: int, body: str | bytes) -> None:
        if self.objects[identity - 1] is not None:
            raise ValueError("PDF object already defined")
        self.objects[identity - 1] = body.encode("ascii") if isinstance(body, str) else body

    def add(self, body: str | bytes) -> int:
        identity = self.reserve()
        self.define(identity, body)
        return identity

    def stream(self, params: str, data: bytes) -> int:
        prefix = f"<< {params} /Length {len(data)} >>\nstream\n".encode("ascii")
        return self.add(prefix + data + b"\nendstream")

    def render(self, root: int) -> bytes:
        output = BytesIO()
        output.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for i, data in enumerate(self.objects, 1):
            if data is None:
                raise ValueError("Unwritten PDF object")
            offsets.append(output.tell())
            output.write(f"{i} 0 obj\n".encode("ascii"))
            output.write(data)
            output.write(b"\nendobj\n")
        first = output.tell()
        output.write(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
        for offset in offsets[1:]:
            output.write(f"{offset:010d} 00000 n \n".encode("ascii"))
        output.write(
            f"trailer\n<< /Size {len(offsets)} /Root {root} 0 R >>\nstartxref\n{first}\n%%EOF\n".encode("ascii")
        )
        return output.getvalue()


@dataclass(frozen=True, slots=True)
class Sheet:
    width: float
    height: float
    margin: float
    name: str

    @property
    def usable_width(self) -> float:
        return self.width - 2 * self.margin

    @property
    def usable_height(self) -> float:
        return self.height - 2 * self.margin - 20

    @classmethod
    def read(cls, options: dict) -> Sheet:
        code = options.get("paper", "a4")
        if code not in SHEETS:
            raise InputError("Choose A4, A3, letter or tabloid paper.")
        width, height = SHEETS[code]
        if options.get("landscape"):
            width, height = height, width
        margin = number(options.get("margin", 15), "nonprintable margin", 8, min(width, height) / 3)
        return cls(width, height, margin, code.upper())


@dataclass(slots=True)
class Page:
    pdf: Pdf
    sheet: Sheet
    font: int
    commands: list[str]
    images: dict[str, int]

    @classmethod
    def start(cls, pdf: Pdf, sheet: Sheet, font: int) -> Page:
        return cls(pdf, sheet, font, [], {})

    def _pos(self, x: float, y: float) -> str:
        return f"{_pdf_real(points(x))} {_pdf_real(points(self.sheet.height - y))}"

    def text(self, x: float, y: float, value: str, size: float = 9) -> None:
        cleaned = value.encode("ascii", "replace").decode("ascii")
        cleaned = cleaned.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self.commands.append(f"BT /F1 {size:g} Tf {self._pos(x, y)} Td ({cleaned}) Tj ET")

    def line(
        self, ax: float, ay: float, bx: float, by: float,
        width: float = .22, shade: float = 0,
    ) -> None:
        self.commands.append(
            f"{shade:g} G {points(width):.4f} w {self._pos(ax, ay)} m {self._pos(bx, by)} l S"
        )

    def image(self, x: float, y: float, w: float, h: float, original: np.ndarray) -> None:
        stride, length = original.shape[1], original.shape[0]
        if original.shape[2] == 4:
            alpha = original[:, :, 3:] / 255
            colors = np.rint(original[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
        else:
            colors = original
        ref = self.pdf.stream(
            f"/Type /XObject /Subtype /Image /Width {stride} /Height {length} /ColorSpace /DeviceRGB"
            " /BitsPerComponent 8 /Filter /FlateDecode /Interpolate false",
            compress(np.ascontiguousarray(colors).tobytes(), level=5),
        )
        name = f"Im{len(self.images) + 1}"
        self.images[name] = ref
        width, height = _pdf_real(points(w)), _pdf_real(points(h))
        self.commands.append(f"q {width} 0 0 {height} {self._pos(x, y + h)} cm /{name} Do Q")

    def marks(self, x: float, y: float, w: float, h: float) -> None:
        for dx, dy in ((0, 0), (w, 0), (0, h), (w, h)):
            sign_x = -1 if dx == 0 else 1
            sign_y = -1 if dy == 0 else 1
            bx, by = x + dx, y + dy
            self.line(bx + 1 * sign_x, by, bx + 4 * sign_x, by)
            self.line(bx, by + 1 * sign_y, bx, by + 4 * sign_y)

    def pdf_page(self, parent: int) -> int:
        content = self.pdf.stream("", "\n".join(self.commands).encode("ascii"))
        dimensions = f"{_pdf_real(points(self.sheet.width))} {_pdf_real(points(self.sheet.height))}"
        assets = " ".join(f"/{name} {ref} 0 R" for name, ref in self.images.items())
        return self.pdf.add(
            f"<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 {dimensions}] "
            f"/Resources << /Font << /F1 {self.font} 0 R >> /XObject << {assets} >> >> "
            f"/Contents {content} 0 R >>"
        )


def _proof_mark(page: Page, left: float, top: float) -> None:
    length = 25.0
    page.line(left, top, left + length, top)
    for i in range(26):
        size = 1.95 if i % 5 == 0 else .8
        page.line(left + i, top - size, left + i, top + size)
    page.text(left + 31, top + 1, "25 mm control - print at 100%", 8)


def _render_pages(sheet: Sheet, draw) -> bytes:
    objects = Pdf()
    root = objects.reserve()
    pages = objects.reserve()
    font = objects.add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    ordered = [page.pdf_page(pages) for page in draw(objects, font)]
    children = " ".join(f"{page} 0 R" for page in ordered)
    objects.define(pages, f"<< /Type /Pages /Count {len(ordered)} /Kids [{children}] >>")
    objects.define(root, f"<< /Type /Catalog /Pages {pages} 0 R >>")
    return objects.render(root)


def print_original(
    source: Original, area: Rect, calibration: dict | None, pitch: Lens | None, options: dict,
) -> Reading:
    if not calibration:
        raise InputError("Mark and save a ruler span on the printable original first.")
    sheet = Sheet.read(options)
    scaled = ruler_report(area, calibration, pitch.pitch if pitch else None)
    width, height = scaled["width_mm"], scaled["height_mm"]
    if width + 10 > sheet.usable_width or height + 15 > sheet.usable_height:
        raise InputError(
            f"The {width:.2f} × {height:.2f} mm image will not fit at actual size. Choose a larger sheet or crop."
        )
    img = source.frame.rgba[area.slices]
    marks = [outline(area, "Native print crop")]
    if pitch:
        marks.extend(pitch.marks(area))
    x, y = (sheet.width - width) / 2, sheet.margin + 16

    def draw(pdf: Pdf, font: int) -> list[Page]:
        page = Page.start(pdf, sheet, font)
        page.text(sheet.margin, sheet.margin, f"AngleProof / {source.name}", 12)
        page.text(sheet.margin, sheet.margin + 6.5, f"{width:.3f} x {height:.3f} mm / native raster at 100%", 8)
        page.image(x, y, width, height, img)
        page.marks(x, y, width, height)
        _proof_mark(page, sheet.margin, sheet.height - sheet.margin)
        return [page]

    result = Reading("press", "Physical proof sheet")
    result.include(source)
    result.fields = {
        **scaled, "source_field": area.as_dict(),
        "paper": sheet.name, "paper_mm": [sheet.width, sheet.height],
        "crop_origin_mm": [round(x, 5), round(y, 5)],
        "px_per_mm": calibration["px_per_mm"],
        "scale_reference": calibration,
        "cut_to_nearest_rib": False,
    }
    result.rows = [{
        "left_mm": round(x, 5), "top_mm": y, "width_mm": width,
        "height_mm": height, "native_pixels": int(area.area),
    }]
    result.marks = marks
    result.files["proof-actual-size.pdf"] = _render_pages(sheet, draw)
    result.files["oriented-print-crop.png"] = to_png(img)
    result.scope = {"source_id": source.id, "field": area.as_dict()}
    result.hints.append("Print Actual size or 100% and check the 25 mm rule on the paper before measuring.")
    return result


def _trial_lenses(plan: ViewPlan, ruler: dict, start: float, step: float, count: int, x_anchor: float, y_anchor: float):
    geometry = plan.lens
    coordinate = geometry.coordinate(x_anchor, y_anchor)
    for index in range(count):
        lpi = start + index * step
        if lpi < 8 or lpi > 240:
            raise InputError("All test frequencies must fall between 8 and 240 lenses per inch.")
        pitch = 25.4 * ruler["px_per_mm"] / lpi
        if pitch <= plan.slots:
            raise InputError("A trial step is too fine for the current image scale and view count.")
        travel = x_anchor - pitch * coordinate - geometry.slope * y_anchor
        yield index + 1, lpi, replace(plan, lens=replace(geometry, pitch=pitch, offset=travel))


def staircase(
    plane: Original, area: Rect, ruler: dict | None, plan: ViewPlan,
    views: list[Original], options: dict,
) -> Reading:
    if ruler is None:
        raise InputError("Set the physical ruler on the artwork plane before making test strips.")
    if area.area * len(views) > 1_200_000:
        raise InputError("Use a smaller crop for a pitch test with multiple artwork views.")
    count = integer(options.get("trial_count", 5), "number of trial strips", 2, 9)
    center_lpi = 25.4 * ruler["px_per_mm"] / plan.lens.pitch
    step = number(options.get("trial_step_lpi", .3), "pitch interval", .01, 10.)
    start = number(options.get("trial_start_lpi", center_lpi - (count - 1) * step / 2),
                   "first trial pitch", 8, 240)
    sheet = Sheet.read(options)
    scale = ruler["px_per_mm"]
    width, height = area.w / scale, area.h / scale
    if width + 9 > sheet.usable_width or height + 14 > sheet.usable_height:
        raise InputError("At actual size this test strip does not fit within the selected paper.")
    anchor_x, anchor_y = area.center
    drawings = list(_trial_lenses(plan, ruler, start, step, count, anchor_x, anchor_y))
    strips = []
    result = Reading("staircase", "Pitch ladder on actual paper")
    result.include(plane, *views)
    result.marks = [outline(area, "Pitch trial"), segment((anchor_x, area.y), (anchor_x, area.bottom - 1), "Common phase")]
    for index, lpi, trial in drawings:
        reading = render_artwork(plane, area, trial, views)
        output = reading.files["interlaced-artwork.png"]
        result.files[f"step-{index:02d}.png"] = output
        with Image.open(BytesIO(output)) as raster:
            strips.append(np.array(raster))
        result.rows.append({
            "trial": index,
            "lenses_per_inch": round(lpi, 6),
            "pitch_px": round(trial.lens.pitch, 6),
            "phase_at_anchor": round(float(trial.lens.phase(anchor_x, anchor_y)), 7),
            "opaque_pixels": reading.fields["supported"],
        })

    item_height = height + 12
    per_page = max(1, int((sheet.usable_height - 8) // item_height))

    def draw(pdf: Pdf, font: int) -> list[Page]:
        pages = []
        for offset in range(0, count, per_page):
            page = Page.start(pdf, sheet, font)
            page.text(sheet.margin, sheet.margin, f"Pitch ladder / {offset + 1} to {min(offset + per_page, count)}", 12)
            where = sheet.margin + 14
            x = (sheet.width - width) / 2
            for index in range(offset, min(offset + per_page, count)):
                line = result.rows[index]
                label = f"Strip {index + 1}: {line['lenses_per_inch']:.3f} lenses per inch"
                page.text(x, where - 4, label, 8)
                page.image(x, where, width, height, strips[index])
                page.marks(x, where, width, height)
                where += item_height
            _proof_mark(page, sheet.margin, sheet.height - sheet.margin)
            pages.append(page)
        return pages

    result.fields = {
        "base_lenses_per_inch": round(center_lpi, 6),
        "strips": count, "pages": ceil(count / per_page), "on": sheet.name,
        "strip_mm": [round(width, 6), round(height, 6)],
        "phase_anchor": [anchor_x, anchor_y],
    }
    result.files["actual-size-pitch-ladder.pdf"] = _render_pages(sheet, draw)
    result.scope = {"source_id": plane.id, "field": area.as_dict()}
    result.hints.append("All strips hold one phase at the center mark while changing the lens frequency.")
    return result


def pitch_station(
    source: Original, first: tuple[float, float], last: tuple[float, float], cycles: int,
    lens: Lens | None, ruler: dict | None,
) -> Reading:
    board = Rect(0, 0, *source.frame.size)
    if not (board.contains(*first) and board.contains(*last)):
        raise InputError("Both observed rib marks must be inside the original.")
    slope = lens.slope if lens else 0
    corrected = last[0] - first[0] - slope * (last[1] - first[1])
    if abs(corrected) < cycles:
        raise InputError("Mark farther apart ribs, or confirm the recorded rib count.")
    spacing = abs(corrected) / cycles
    basis = {
        "first": list(first), "last": list(last), "count_between": cycles,
        "transverse_spacing_px": abs(corrected), "observed_pitch_px": round(spacing, 7),
        "per_mm": round(ruler["px_per_mm"] / spacing, 7) if ruler else None,
        "observed_lenses_per_inch": round(25.4 * ruler["px_per_mm"] / spacing, 7) if ruler else None,
    }
    if lens:
        basis["pitch_deviation_px"] = round(spacing - lens.pitch, 7)
        basis["phase_error_at_last_rib"] = round(float(lens.coordinate(*last) - lens.coordinate(*first) -
                                                      np.sign(corrected) * cycles), 7)
    result = Reading("pitch-check", "Print rib ruler backcheck", fields=basis)
    result.include(source)
    result.marks = [segment(first, last, f"{cycles} lens spacings")]
    result.scope = {"source_id": source.id}
    result.hints.append("Count spaces between matching rib edges on a flat, oriented image.")
    return result




def dimension_probe(
    source: Original,
    crop: Rect,
    location: tuple[float, float],
    calibration: dict | None,
    lens: Lens | None,
) -> Reading:
    """Translate a reference point into possible physical trim sides."""
    if calibration is None:
        raise InputError("Adopt a ruler before checking distances from a cut.")
    if not crop.contains(*location):
        raise InputError("Mark a point inside the intended cut rectangle.")
    x, y = location
    px_per_mm = calibration["px_per_mm"]
    sides = {
        "Left": ((crop.x - .5, y), x - crop.x + .5),
        "Right": ((crop.right - .5, y), crop.right - .5 - x),
        "Top": ((x, crop.y - .5), y - crop.y + .5),
        "Bottom": ((x, crop.bottom - .5), crop.bottom - .5 - y),
    }
    result = Reading("trim-probe", "Physical distances to the cut edges")
    result.include(source)
    result.fields = {
        **ruler_report(crop, calibration),
        "location_px": list(location),
        "millimeters_from_cut_origin": [sides["Left"][1] / px_per_mm, sides["Top"][1] / px_per_mm],
        "closest_cut_edge": min(sides, key=lambda side: sides[side][1]),
    }
    result.marks.append(outline(crop, "Cut field"))
    if lens:
        ridge = int(np.rint(lens.coordinate(x, y)))
        predicted = float(lens.column(ridge, y))
        signed = x - predicted
        result.fields.update({
            "nearest_rib": ridge, "rib_at_row_x": round(predicted, 6),
            "signed_to_rib_mm": round(signed / px_per_mm, 8),
        })
        if crop.x - .5 <= predicted <= crop.right - .5:
            result.marks.append(segment((predicted, max(crop.y, y - 10)),
                                        (predicted, min(crop.bottom - 1, y + 10)), "Nearest lens rib"))
    for side, (edge, pixels) in sides.items():
        scaled = pixels / px_per_mm
        result.rows.append({
            "edge": side,
            "edge_x": edge[0], "edge_y": edge[1],
            "distance_px": round(pixels, 7), "distance_mm": round(scaled, 7),
        })
        if side == result.fields["closest_cut_edge"]:
            result.marks.append(segment(location, edge, f"{scaled:.2f} mm", "orange"))
    result.scope = {"source_id": source.id, "field": crop.as_dict(), "point": list(location)}
    result.hints.append("The indicated cut is the half-pixel boundary of the native raster crop.")
    return result
