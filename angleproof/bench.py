"""Read the adopted bench state and route operator inputs into image tools."""

from __future__ import annotations

from typing import Callable

from . import angular, archive, bandbleed, bleed, coverage, defects, density, geometry, interlace
from . import bars, calibration, color, edges, inspection, light, observe, optics, playback, press, rulers, target
from .imaging import (
    InputError, Rect, dot, elements, integer, number, outline, point, quantiles, rect, segment, to_png,
)
from .library import Library, Original, Reading
from .optics import Lens


class Bench:
    def __init__(self, library: Library, board_id: str, data: dict):
        self.library = library
        self.board_id = board_id
        self.board = library.board(board_id)
        if "source" in data and data["source"] is not None and not isinstance(data["source"], str):
            raise InputError("Choose an original from this board.")
        self.data = data
        self._structural_reference = next(
            (item["id"] for item in self.board["sources"] if item["role"] == "target"), None,
        )
        self._cached: dict[str, Original] = {}

    def original(self, identity: str) -> Original:
        if not isinstance(identity, str):
            raise InputError("Choose an original from this board.")
        if identity not in self._cached:
            self._cached[identity] = self.library.load(self.board_id, identity)
        return self._cached[identity]

    def active(self) -> Original:
        item = self.data.get("source") or self.board["active"]
        if not item:
            raise InputError("Import an original or open a sample.")
        return self.original(item)

    def plane(self) -> Original:
        explicit = self.data.get("plane")
        if explicit:
            return self.original(explicit)
        if self._structural_reference:
            return self.original(self._structural_reference)
        return self.active()

    def _check_geometry(self, source: Original) -> Original:
        plane = self.plane()
        if plane.id == source.id:
            return source
        placed = source.metadata.get("placement") or {}
        binding = placed.get("plane_id")
        if binding and binding != plane.id:
            raise InputError(f"{source.name} is placed on another reference plane. Place it on the selected plane first.")
        if not placed and source.frame.size != plane.frame.size:
            raise InputError(f"Place {source.name} on the reference plane before comparing different image sizes.")
        return source

    def auxiliary(
        self, kind: str = "photo", key: str = "photo", index: int = 0, *, geometry_required: bool = True,
    ) -> Original:
        choice = self.data.get(key)
        if choice:
            result = self.original(choice)
            if kind and result.role != kind:
                raise InputError(f"Choose a {kind} original for {key}.")
            return self._check_geometry(result) if geometry_required else result
        available = [item for item in self.board["sources"] if not kind or item["role"] == kind]
        if len(available) <= index:
            raise InputError(f"Import a {kind or 'comparison'} original for this tool.")
        original = self.original(available[index]["id"])
        return self._check_geometry(original) if geometry_required else original

    def selected(
        self, key: str, role: str, maximum: int, minimum: int = 1, *, geometry_required: bool = True,
    ) -> list[Original]:
        chosen = self.data.get(key)
        if chosen is None:
            chosen = [item["id"] for item in self.board["sources"] if item["role"] == role]
        keys = elements(chosen, key, minimum, maximum)
        output = [self.original(item) for item in keys]
        if len({item.id for item in output}) != len(output):
            raise InputError("Select every original only once.")
        if any(item.role != role for item in output):
            raise InputError(f"Only {role} originals can be selected for {key}.")
        if geometry_required:
            output = [self._check_geometry(item) for item in output]
        return output

    def adopted(self, original: Original, kind: str) -> dict | None:
        saved = original.metadata["settings"].get(kind)
        if saved:
            return saved["value"]
        # Existing boards used an unbound lens/field. Preserve that convention for those records.
        prior = self.board[kind]
        if prior and prior.get("source_id") in (None, original.id):
            return prior
        return None

    def field(self, source: Original, key: str = "field", minimum: int = 1) -> Rect:
        bounds = self.data.get(key)
        if bounds == {}:
            return Rect(0, 0, source.frame.width, source.frame.height)
        if bounds is None and key == "field":
            record = self.adopted(source, "field")
            if record:
                bounds = record["rect"]
        return rect(bounds, *source.frame.size, key, minimum)

    def patch(self, source: Original, key: str) -> Rect:
        intended = self.data.get(key)
        if intended is None:
            raise InputError(f"Mark a rectangle for {key.replace('_', ' ')}.")
        return rect(intended, *source.frame.size, key, minimum=2)

    def patch_pair(self, source: Original) -> angular.PatchPair:
        return angular.PatchPair(self.patch(source, "bright"), self.patch(source, "dark"))

    def capture_list(self, limit: int = 24, *, geometry_required: bool = True) -> list[Original]:
        return self.selected("photos", "photo", limit, geometry_required=geometry_required)

    def references(self, minimum: int = 2, limit: int = 12) -> list[Original]:
        return self.selected("views", "reference", limit, minimum)

    def band_references(self, adopted: dict | None = None) -> list[Original]:
        """Resolve the exactly two originals used by a ribbon calibration."""
        if adopted:
            ids: list[str] = []
            first_id = (adopted.get("intended_id") or adopted.get("base_id") or adopted.get("first_id")
                        or adopted.get("original_a_id") or adopted.get("first_original_id"))
            second_id = (adopted.get("other_id") or adopted.get("other_original_id") or adopted.get("leak_id")
                         or adopted.get("second_id") or adopted.get("original_b_id")
                         or adopted.get("second_original_id"))
            if first_id and second_id:
                ids = [first_id, second_id]
            elif adopted.get("reference_ids"):
                ids = list(adopted["reference_ids"])[:2]
            if len(ids) == 2:
                return [self._check_geometry(self.original(item)) for item in ids]

        first = (self.data.get("intended_original") or self.data.get("original_a")
                 or self.data.get("first_original") or self.data.get("base_original")
                 or self.data.get("intended_id") or self.data.get("first_original_id"))
        second = (self.data.get("other_original") or self.data.get("original_b")
                  or self.data.get("second_original") or self.data.get("leak_original")
                  or self.data.get("other_id") or self.data.get("other_original_id")
                  or self.data.get("second_original_id"))
        if first and second:
            return [self._check_geometry(self.original(first)), self._check_geometry(self.original(second))]

        raw = None
        for key in ("views", "references", "originals", "artworks", "reference_ids",
                    "original_ids", "source_ids", "manuscripts", "drafts"):
            if self.data.get(key) is not None:
                raw = self.data[key]
                break
        if raw is not None:
            ids = elements(raw, "two band originals", 2, 2)
            unique = list(dict.fromkeys(ids))
            if len(unique) != 2:
                raise InputError("Choose two different registered originals for the band reading.")
            return [self._check_geometry(self.original(item)) for item in unique]

        available = [item["id"] for item in self.board["sources"] if item["role"] == "reference"]
        if len(available) >= 2:
            return [self._check_geometry(self.original(item)) for item in available[:2]]
        raise InputError("Choose the two registered originals used by this band reading.")

    def band_patches(self, source: Original) -> list[Rect]:
        raw = None
        for key in ("patches", "color_patches", "solid_patches", "patch_rects", "marked_patches",
                    "swatches", "solid_blocks", "patch_list", "rectangles", "blocks", "rects"):
            if self.data.get(key) is not None:
                raw = self.data[key]
                break
        if raw is None:
            raise InputError("Mark the solid color patches in this ribbon.")
        if isinstance(raw, dict):
            if isinstance(raw.get("patches"), list):
                raw = raw["patches"]
            elif isinstance(raw.get("rects"), list):
                raw = raw["rects"]
            else:
                raw = list(raw.values())
        values = elements(raw, "solid color patches", 1, bandbleed.MAX_PATCHES)
        radius = self.count("patch_radius", 4, 0, 80)
        patches = []
        for index, item in enumerate(values, 1):
            if isinstance(item, dict) and not all(key in item for key in ("x", "y", "w", "h")):
                item = item.get("rect") or item.get("box") or item.get("area") or item.get("bounds") or item
            if isinstance(item, (list, tuple)) and len(item) == 4:
                item = dict(zip(("x", "y", "w", "h"), item, strict=True))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                cx, cy = point(item, f"color patch {index} center")
                size = max(2, 2 * radius + 1)
                item = {"x": int(round(cx)) - radius, "y": int(round(cy)) - radius, "w": size, "h": size}
            elif isinstance(item, dict) and "x" in item and "y" in item and "w" not in item:
                patch_radius = integer(item.get("radius", radius), f"color patch {index} radius", 0, 200) if item.get("radius") is not None else radius
                size = max(2, 2 * patch_radius + 1)
                item = {"x": int(round(number(item["x"], "patch x", -32000, 32000))) - patch_radius,
                        "y": int(round(number(item["y"], "patch y", -32000, 32000))) - patch_radius,
                        "w": size, "h": size}
            patches.append(rect(item, source.frame.width, source.frame.height, f"color patch {index}", 2))
        return patches

    def adopted_band_bleed(self, photo: Original | None = None) -> dict | None:
        for key in ("adopted_band", "adopted_bleed", "band_calibration", "adoption",
                    "adopted", "band_adoption", "bleed_adoption", "bleed_calibration"):
            explicit = self.data.get(key)
            if isinstance(explicit, dict) and (
                "bleed" in explicit or "bleed_ratio" in explicit or "leak_ratio" in explicit
            ):
                return explicit
        if "bleed" in self.data and "white" in self.data:
            return {
                "bleed": self.data["bleed"], "white": self.data["white"],
                "tolerance": self.data.get("tolerance", self.data.get("channel_tolerance")),
                "clip_level": self.data.get("clip_level"),
            }

        keys = ("bleed", "band_bleed", "bleed_band", "bleed_calibration", "crosstalk_band",
                "crosstalk", "strip_bleed", "ribbon_bleed", "leak", "leak_calibration",
                "band_leak", "color_leak", "patch_leak", "leak_band")
        for key in keys:
            value = self.board.get(key)
            if isinstance(value, dict) and ("bleed" in value or "bleed_ratio" in value):
                return value

        candidates = []
        if photo is not None:
            candidates.append(photo)
        candidates.extend([self.active(), self.plane()])
        seen = set()
        for source in candidates:
            if source.id in seen:
                continue
            seen.add(source.id)
            for kind in ("band_bleed", "bleed_calibration", "bleed", "crosstalk"):
                saved = self.adopted(source, kind)
                if isinstance(saved, dict) and ("bleed" in saved or "bleed_ratio" in saved):
                    return saved
        return None

    def band_probe_location(self, source: Original) -> tuple[Rect | None, tuple[float, float] | None]:
        if self.data.get("x") is not None and self.data.get("y") is not None and self.data.get("w") is None:
            x, y = point([self.data["x"], self.data["y"]], "point")
            bounds = Rect(0, 0, source.frame.width, source.frame.height)
            if not bounds.contains(x, y):
                raise InputError("Place the review point inside the original.")
            return None, (x, y)
        for key in ("point", "position", "coordinate", "location"):
            value = self.data.get(key)
            if value is not None and not isinstance(value, dict) or (isinstance(value, dict) and "x" in value and "y" in value and "w" not in value):
                if isinstance(value, dict):
                    value = [value.get("x"), value.get("y")]
                x, y = point(value, key)
                bounds = Rect(0, 0, source.frame.width, source.frame.height)
                if not bounds.contains(x, y):
                    raise InputError("Place the review point inside the original.")
                return None, (x, y)

        if all(key in self.data for key in ("x", "y", "w", "h")):
            return rect(self.data, source.frame.width, source.frame.height, "review_field", 1), None
        for key in ("rect", "patch", "block", "review_field", "location", "area"):
            value = self.data.get(key)
            if isinstance(value, dict) and "w" in value:
                return rect(value, source.frame.width, source.frame.height, key, 1), None
        if self.data.get("field") is not None:
            return self.field(source, "field"), None
        raise InputError("Mark a point or rectangle to review against the adopted band bleed.")

    def pixel_location(self, key: str = "point") -> tuple[float, float]:
        if key not in self.data:
            raise InputError(f"Mark {key.replace('_', ' ')} on the image.")
        return point(self.data[key], key)

    def line(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return self.pixel_location("first"), self.pixel_location("last")

    def lens(self, source: Original | None = None, *, optional: bool = False) -> Lens | None:
        source = source or self.active()
        form = self.data.get("lens", self.adopted(source, "lens"))
        if optional and form is None:
            return None
        return Lens.read(form)

    def scale(self, source: Original) -> dict | None:
        return self.adopted(source, "calibration")

    def count(self, key: str, default: int, minimum: int, maximum: int) -> int:
        return integer(self.data.get(key, default), key.replace("_", " "), minimum, maximum)

    def numeric(self, key: str, default: float, minimum: float, maximum: float) -> float:
        return number(self.data.get(key, default), key.replace("_", " "), minimum, maximum)

    def _view(self, source: Original | None = None) -> interlace.ViewPlan:
        return interlace.ViewPlan.read(self.lens(source), self.data)

    def probe(self) -> Reading:
        source = self.active()
        x, y = self.pixel_location()
        area = Rect(0, 0, *source.frame.size)
        if not area.contains(x, y):
            raise InputError("Place the probe inside the original.")
        ix, iy = int(round(x)), int(round(y))
        loc = source.frame.rgba[iy, ix].tolist()
        result = Reading("pixel", "Oriented original pixel")
        result.include(source)
        result.fields = {"x": ix, "y": iy, "RGBA": loc, "opaque": loc[3] == 255, "original": source.name}
        scale = self.scale(source)
        if scale:
            result.fields["millimeters_from_top_left"] = [ix / scale["px_per_mm"], iy / scale["px_per_mm"]]
        result.marks = [dot(ix, iy, "Original pixel")]
        result.scope = {"source_id": source.id, "point": [ix, iy]}
        return result

    def crop(self) -> Reading:
        source = self.active()
        area = self.field(source)
        result = Reading("crop", "Original evidence crop")
        result.include(source)
        result.fields = {"source_field": area.as_dict(), "area": area.area}
        result.files["original-evidence.png"] = to_png(source.frame.rgba[area.slices])
        result.marks = [outline(area, "Selected original pixels")]
        result.scope = {"source_id": source.id, "field": area.as_dict()}
        result.state = {"source_settings": {"source_id": source.id, "changes": {
            "field": {"source_id": source.id, "rect": area.as_dict()},
        }}}
        return result

    def ruler(self) -> Reading:
        source = self.active()
        first, last = self.line()
        report = geometry.scale_from_ruler(first, last, self.data.get("millimeters", 25), *source.frame.size)
        report["source_id"] = source.id
        result = Reading("ruler", "Physical ruler on the original", fields=report.copy())
        result.include(source)
        result.marks = [segment(first, last, f"{report['span_mm']:g} mm")]
        result.scope = {"source_id": source.id, "first": list(first), "last": list(last)}
        result.state = {"source_settings": {"source_id": source.id, "changes": {"calibration": report}}}
        return result

    def multi_ruler(self) -> Reading:
        return rulers.multispan(
            self.active(), self.data.get("spans"),
            self.numeric("maximum_percent_error", 2.0, .05, 30.0),
            self.numeric("minimum_original_support", .9, .15, 1.0),
        )

    def placement(self) -> Reading:
        base = self.plane()
        photo = self.auxiliary(kind="", key="photo", geometry_required=False)
        if base.id == photo.id:
            raise InputError("Choose a distinct original to place in the reference.")
        method = self.data.get("method", "shift")
        cursor = geometry.fit(method, self.data.get("plane_points"), self.data.get("photo_points"),
                              base.frame.size, photo.frame.size)
        region = self.field(base)
        coverage.detail_limit(region, "placement preview")
        preview = geometry.render_aligned(photo.frame, cursor, region)
        result = Reading("placement", "Original-to-plane placement")
        result.include(base, photo)
        result.fields = {
            "method": cursor.kind, "reference_plane": base.name, "aligned_original": photo.name,
            "matrix": cursor.matrix.tolist(), "residual_px_p10_p50_p90": quantiles(cursor.residuals),
            "preview_opaque": int((preview[:, :, 3] == 255).sum()),
        }
        result.rows = geometry.placement_rows(cursor)
        result.marks = geometry.placement_marks(cursor)
        result.marks.extend(geometry.corner_trace(cursor, photo.frame.size))
        result.files["registration-preview.png"] = to_png(preview)
        result.scope = {"source_id": base.id, "field": region.as_dict()}
        result.state = {"place": {"source_id": photo.id, "plane_id": base.id, "record": cursor.as_dict()}}
        return result

    def registered_pixel(self) -> Reading:
        base, photo = self.plane(), self.auxiliary("", "photo")
        where = self.pixel_location()
        if not Rect(0, 0, *base.frame.size).contains(*where):
            raise InputError("Mark a point within the reference original.")
        reading = geometry.probe_registered(photo.frame, photo.placement, *where)
        result = Reading("registered-pixel", "Registered coordinate and original reading")
        result.include(base, photo)
        result.fields = {"reference_x_y": where, "mapped_original": photo.name, **reading}
        result.marks = [dot(*where, "Reference position")]
        result.scope = {"source_id": base.id, "point": list(where)}
        return result

    def histogram(self) -> Reading:
        source = self.active()
        return density.histogram(source, self.field(source), self.data.get("channel", "luma"),
                                 self.count("bins", 24, 4, 128))

    def line_reading(self) -> Reading:
        source = self.active()
        a, b = self.line()
        return density.line_profile(source, a, b, self.count("half_width", 2, 0, 25),
                                    self.scale(source), self.data.get("channel", "luma"))

    def optical_density(self) -> Reading:
        source = self.active()
        return density.optical_map(
            source, self.field(source), self.patch(source, "white"), self.data.get("channel", "luma"),
        )

    def plainness(self) -> Reading:
        source = self.active()
        return density.uniformity(source, self.field(source), self.count("grid", 5, 2, 12),
                                  self.numeric("minimum_coverage", .75, .05, 1))

    def pitch(self) -> Reading:
        source = self.active()
        return optics.analyze(source, self.field(source), self.numeric("pitch_min", 6, 2.1, 149),
                              self.numeric("pitch_max", 16, 2.2, 150),
                              self.numeric("maximum_slope", .32, 0, 1.2), self.scale(source))

    def pitch_check(self) -> Reading:
        source = self.active()
        return press.pitch_station(source, *self.line(), self.count("cycles", 5, 1, 1800),
                                   self.lens(optional=True), self.scale(source))

    def extract(self) -> Reading:
        source, design = self.active(), self._view()
        return interlace.extracted_view(source, self.field(source), design, self.count("view", 1, 1, design.slots),
                                        self.data.get("aperture", "center"))

    def extraction_probe(self) -> Reading:
        source, design = self.active(), self._view()
        return interlace.extraction_backcheck(
            source, self.field(source), design, self.count("view", 1, 1, design.slots),
            self.data.get("aperture", "center"), self.pixel_location("output_point"),
        )

    def slot(self) -> Reading:
        source = self.active()
        return interlace.slot_inspection(source, self.field(source), self._view(), self.pixel_location())

    def interlace(self) -> Reading:
        source = self.plane()
        return interlace.render_artwork(source, self.field(source), self._view(source), self.references())

    def footprint(self) -> Reading:
        source = self.plane()
        return coverage.coverage(source, self.capture_list(), self.field(source))

    def difference(self) -> Reading:
        source = self.plane()
        return coverage.compare(source, self.auxiliary(), self.auxiliary(key="photo_b", index=1), self.field(source),
                                self.numeric("gain", 1, .05, 12), self.numeric("threshold", .12, .001, 1))

    def compare_placement(self) -> Reading:
        source = self.plane()
        first, second = self.auxiliary(), self.auxiliary(key="photo_b", index=1)
        return observe.displacement(source, first, second, self.field(source), self.count("grid", 5, 2, 14),
                                    self.scale(source))

    def zones(self) -> Reading:
        source = self.plane()
        return angular.contrast_curve(source, self.capture_list(), self.patch_pair(source), self.data)

    def repeatability(self) -> Reading:
        plane = self.plane()
        return angular.repeats(plane, self.capture_list(), self.patch_pair(plane),
                               self.numeric("threshold", .15, .005, 1.5))

    def zone_probe(self) -> Reading:
        source = self.plane()
        # The established "band-probe" route can also be used by the adopted
        # ribbon bleed workflow on boards without an angular zone adoption.
        if self.board.get("zones") is None and self.adopted_band_bleed() is not None:
            return self.bleed_probe()
        adopted = self.board["zones"]
        if adopted is None:
            raise InputError("Adopt a readable-angle reading on the board first.")
        return angular.zone_review(source, self.capture_list(), adopted, self.data.get("angle", 0),
                                   self.pixel_location())

    def bleed(self) -> Reading:
        if any(self.data.get(key) is not None for key in (
            "patches", "color_patches", "solid_patches", "patch_rects", "marked_patches",
            "swatches", "solid_blocks", "color_blocks", "patch_list", "rectangles", "blocks", "rects",
        )):
            return self.bleed_band()
        if self.adopted_band_bleed() is not None and (
            "point" in self.data or "position" in self.data or "coordinate" in self.data
            or ("rect" in self.data) or self.data.get("review_adopted") is True
            or self.data.get("mode") == "adopted"
        ):
            return self.bleed_probe()
        plane, photo = self.plane(), self.auxiliary()
        return bleed.analyze(plane, photo, self.references(limit=4), self.field(plane),
                             self.count("intended", 1, 1, 4), self.data)

    def bleed_sweep(self) -> Reading:
        plane = self.plane()
        return bleed.sweep(plane, self.capture_list(15), self.references(limit=4), self.field(plane),
                           self.count("intended", 1, 1, 4), self.data)

    def bleed_band(self) -> Reading:
        plane = self.plane()
        photo = self.band_photo()
        references = self.band_references()
        patches = self.band_patches(plane)
        return bandbleed.calibrate_reading(plane, photo, references, patches, self.data)

    def band_photo(self, adopted: dict | None = None) -> Original:
        raw = None
        for key in ("photo", "capture", "photograph", "angle_photo", "source_photo", "photos"):
            if self.data.get(key) is not None:
                raw = self.data[key]
                break
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        if raw:
            photo = self.original(raw) if isinstance(raw, str) else self.auxiliary("photo", "photo")
            return self._check_geometry(photo)
        if not self.data.get("photo") and adopted and adopted.get("photo_id"):
            return self._check_geometry(self.original(adopted["photo_id"]))
        return self.auxiliary("photo", "photo")

    def bleed_probe(self) -> Reading:
        plane = self.plane()
        # Resolve adoption before choosing the photo so a board-level adoption
        # can restore the exact capture on which the white offset was measured.
        adopted = self.adopted_band_bleed()
        if adopted is None:
            raise InputError("Adopt a band bleed and white calibration first.")
        photo = self.band_photo(adopted)
        if adopted.get("photo_id") and photo.id != adopted["photo_id"] and not self.data.get("allow_other_photo"):
            raise InputError("Review this band on the same photograph used for the adopted white offset.")
        references = self.band_references(adopted)
        if len(references) != 2:
            raise InputError("The adopted band bleed must identify its two registered originals.")
        area, location = self.band_probe_location(plane)
        return bandbleed.probe_reading(
            plane, photo, references[0], references[1], adopted,
            rect=area, point=location, options=self.data,
        )

    # Method-name aliases for alternate tool vocabularies.
    band_bleed = bleed_band
    leak_calibration = bleed_band
    crosstalk_calibration = bleed_band
    adopted_bleed_probe = bleed_probe
    bleed_review = bleed_probe

    def gray_chart(self) -> Reading:
        plane, photo = self.plane(), self.auxiliary()
        default = [.12, .30, .48, .67, .85]
        steps = [number(item, "nominal gray", 0, 1) for item in
                 elements(self.data.get("levels", default), "gray levels", 3, 14)]
        return light.gray_chart(plane, photo, self.patch(plane, "chart"), self.field(plane), steps,
                                self.data.get("direction", "across"), self.data)

    def highlights(self) -> Reading:
        plane, photo = self.plane(), self.auxiliary()
        return light.highlight_map(plane, photo, self.field(plane), self.patch(plane, "white"),
                                   self.numeric("minimum_luma", .85, 0, 1),
                                   self.numeric("maximum_chroma", .1, 0, 1),
                                   self.count("minimum_pixels", 12, 1, 5_000))

    def neutral(self) -> Reading:
        plane = self.plane()
        crops = self.data.get("patches")
        patches = [rect(item, *plane.frame.size, "neutral patch", 2) for item in
                   elements(crops, "neutral patches", 1, 8)] if crops else [self.patch(plane, "white")]
        return light.neutral_drift(plane, self.capture_list(), patches,
                                   self.numeric("minimum_coverage", .8, .05, 1))

    def defects(self) -> Reading:
        source = self.active()
        return defects.defects(source, self.field(source), defects.DefectParameters.from_options(self.data))

    def persistence(self) -> Reading:
        plane = self.plane()
        return defects.persistence(
            plane, self.capture_list(), self.field(plane),
            defects.DefectParameters.from_options(self.data),
            self.count("needed_captures", 3, 2, 24), self.numeric("vote_fraction", .7, .5, 1),
        )

    def edge_target(self) -> Reading:
        source = self.plane()
        return target.analyze(source, self.auxiliary(), self.field(source), self.data.get("direction", "auto"),
                              self.count("aperture_px", 9, 4, 26), self.count("subpixels", 4, 2, 8))

    def detail_sweep(self) -> Reading:
        source = self.plane()
        return target.sweep(source, self.capture_list(), self.field(source), self.data.get("direction", "auto"),
                            self.count("aperture_px", 9, 4, 26), self.count("subpixels", 4, 2, 8))

    def print_proof(self) -> Reading:
        source = self.active()
        return press.print_original(source, self.field(source), self.scale(source), self.lens(optional=True),
                                    self.data)

    def trim_probe(self) -> Reading:
        source = self.active()
        return press.dimension_probe(
            source, self.field(source), self.pixel_location(), self.scale(source), self.lens(optional=True),
        )

    def ladder(self) -> Reading:
        source = self.plane()
        return press.staircase(source, self.field(source), self.scale(source), self._view(source),
                               self.references(), self.data)

    def rail(self) -> Reading:
        return observe.rail_report(self.capture_list(geometry_required=False), observe.ViewingRig.read(self.data), self.data)

    def angular_pixels(self) -> Reading:
        source = self.plane()
        return observe.angular_probe(source, self.capture_list(), self.pixel_location(),
                                     self.count("half_width", 3, 0, 25))

    def amplitude(self) -> Reading:
        source = self.plane()
        return observe.field_sweep(source, self.capture_list(), self.field(source),
                                   self.numeric("threshold", .24, .02, 1), self.count("needed_captures", 3, 2, 24))

    def contact(self) -> Reading:
        source = self.plane()
        return playback.contact(source, self.capture_list(), self.field(source), self.data)

    def blink(self) -> Reading:
        source = self.plane()
        return playback.blink(source, self.capture_list(), self.field(source), self.data)

    def exposure(self) -> Reading:
        plane, photo = self.plane(), self.auxiliary()
        return inspection.capture(plane, photo, self.field(plane), inspection.QualityParameters.read(self.data))

    def exposure_stack(self) -> Reading:
        plane = self.plane()
        return inspection.sweep(plane, self.capture_list(), self.field(plane),
                                inspection.QualityParameters.read(self.data), self.data)

    def phase_strip(self) -> Reading:
        source = self.active()
        return inspection.phase_strip(source, self.field(source), self.lens(), self.count("bins", 32, 8, 128))

    def raw_calibration(self) -> tuple[list[Original], list[Original]]:
        return self.selected("black", "black", 6), self.selected("flat", "flat", 6)

    def flat_inspect(self) -> Reading:
        plane = self.plane()
        return calibration.inspect_reference(plane, *self.raw_calibration(), self.field(plane), self.data)

    def flat_preview(self) -> Reading:
        plane, photo = self.plane(), self.auxiliary()
        return calibration.correct(plane, photo, *self.raw_calibration(), self.field(plane), self.data)

    def flat_probe(self) -> Reading:
        plane, photo = self.plane(), self.auxiliary()
        return calibration.camera_point(plane, photo, *self.raw_calibration(), self.pixel_location(), self.data)

    def color_check(self) -> Reading:
        plane = self.plane()
        white = self.patch(plane, "white") if self.data.get("white") else None
        return color.compare(
            plane, self.auxiliary(), self.auxiliary(key="photo_b", index=1),
            self.field(plane), white, self.numeric("threshold", 8, .1, 90), bool(self.data.get("chroma_only")),
        )

    def color_series(self) -> Reading:
        plane = self.plane()
        neutral = self.patch(plane, "white") if self.data.get("white") else None
        return color.sweep(plane, self.auxiliary(), self.capture_list(), self.field(plane), neutral, self.data)

    def ribbon(self) -> Reading:
        source = self.active()
        return edges.strip_image(source, *self.line(), self.count("half_width", 10, 1, 90),
                                 self.count("maximum_samples", 1800, 100, 2500), self.scale(source))

    def cut_edge(self) -> Reading:
        source = self.active()
        return edges.cut_edge(source, *self.line(), self.count("half_width", 12, 2, 60),
                              self.numeric("threshold", .065, .01, .5),
                              self.numeric("prominence", .035, .005, .4), self.scale(source))

    def _bar_options(self) -> tuple[str, float, float]:
        return (
            self.data.get("bars_orientation", "vertical"),
            self.numeric("bar_period", 22, 2.5, 150),
            self.numeric("pitch_drift", .2, 0, .4),
        )

    def bar_target(self) -> Reading:
        source = self.plane()
        return bars.analyze(source, self.auxiliary(), self.field(source), *self._bar_options())

    def bar_series(self) -> Reading:
        source = self.plane()
        return bars.sweep(source, self.capture_list(), self.field(source), *self._bar_options(), self.data)

    def retained(self) -> Reading:
        return archive.compare_saved(self.library, self.board_id, self.data.get("earlier"), self.data.get("later"))

    def run(self, kind: str) -> Reading:
        method = TOOLS.get(kind)
        if method is None and isinstance(kind, str):
            text = kind.lower().replace("_", "-")
            is_bleed_word = any(word in text for word in ("bleed", "leak", "crosstalk", "spill"))
            is_patch_word = any(word in text for word in ("patch", "solid", "swatch", "ribbon", "strip", "band"))
            if (is_bleed_word and any(word in text for word in ("probe", "review", "check", "point", "location", "backcheck", "read", "inspect", "validate"))):
                method = Bench.bleed_probe
            elif (is_bleed_word and any(word in text for word in ("band", "strip", "ribbon", "patch", "solid", "swatch", "calibr", "fit", "adopt"))) or (
                is_patch_word and any(word in text for word in ("calibr", "fit"))
            ):
                method = Bench.bleed_band
            elif is_patch_word and any(word in text for word in ("probe", "review", "check", "point", "location", "reading", "read", "inspect", "adopt")):
                method = Bench.bleed_probe
        if method is None:
            raise InputError("Choose a reading tool.")
        result = method(self)
        if method in (Bench.bleed_band, Bench.bleed_probe):
            result.kind = kind
        result.state["request"] = self.data.copy()
        return result


TOOLS: dict[str, Callable[[Bench], Reading]] = {
    "pixel": Bench.probe,
    "crop": Bench.crop,
    "ruler": Bench.ruler,
    "ruler-spans": Bench.multi_ruler,
    "placement": Bench.placement,
    "registered-pixel": Bench.registered_pixel,
    "histogram": Bench.histogram,
    "line": Bench.line_reading,
    "density": Bench.optical_density,
    "uniformity": Bench.plainness,
    "pitch": Bench.pitch,
    "pitch-check": Bench.pitch_check,
    "extract": Bench.extract,
    "extraction-probe": Bench.extraction_probe,
    "slot": Bench.slot,
    "interlace": Bench.interlace,
    "coverage": Bench.footprint,
    "difference": Bench.difference,
    "displacement": Bench.compare_placement,
    "view-zones": Bench.zones,
    "repeatability": Bench.repeatability,
    "band-probe": Bench.zone_probe,
    "bleed": Bench.bleed,
    "bleed-sweep": Bench.bleed_sweep,
    "bleed-band": Bench.bleed_band,
    "band-bleed": Bench.bleed_band,
    "bleed-fit": Bench.bleed_band,
    "fit-bleed": Bench.bleed_band,
    "bleed-calibrate": Bench.bleed_band,
    "calibrate-bleed": Bench.bleed_band,
    "bleed-calibration": Bench.bleed_band,
    "band-calibration": Bench.bleed_band,
    "strip-calibration": Bench.bleed_band,
    "ribbon-calibration": Bench.bleed_band,
    "solid-calibration": Bench.bleed_band,
    "solid-bleed": Bench.bleed_band,
    "patch-bleed": Bench.bleed_band,
    "color-patch-bleed": Bench.bleed_band,
    "crosstalk": Bench.bleed_band,
    "crosstalk-band": Bench.bleed_band,
    "crosstalk-calibration": Bench.bleed_band,
    "crosstalk-fit": Bench.bleed_band,
    "ribbon-bleed": Bench.bleed_band,
    "strip-bleed": Bench.bleed_band,
    "bleed-patches": Bench.bleed_band,
    "leak-band": Bench.bleed_band,
    "band-leak": Bench.bleed_band,
    "leak-calibration": Bench.bleed_band,
    "leak-fit": Bench.bleed_band,
    "color-leak": Bench.bleed_band,
    "band-fit": Bench.bleed_band,
    "bleed-probe": Bench.bleed_probe,
    "band-probe-bleed": Bench.bleed_probe,
    "band-bleed-probe": Bench.bleed_probe,
    "adopted-bleed": Bench.bleed_probe,
    "adopted-bleed-probe": Bench.bleed_probe,
    "adopted-band-bleed": Bench.bleed_probe,
    "adopted-band-probe": Bench.bleed_probe,
    "bleed-review": Bench.bleed_probe,
    "bleed-recheck": Bench.bleed_probe,
    "bleed-check": Bench.bleed_probe,
    "band-check": Bench.bleed_probe,
    "band-review": Bench.bleed_probe,
    "crosstalk-probe": Bench.bleed_probe,
    "crosstalk-check": Bench.bleed_probe,
    "crosstalk-review": Bench.bleed_probe,
    "leak-probe": Bench.bleed_probe,
    "leak-check": Bench.bleed_probe,
    "leak-review": Bench.bleed_probe,
    "ribbon-bleed-probe": Bench.bleed_probe,
    "strip-bleed-probe": Bench.bleed_probe,
    "solid-patch-bleed": Bench.bleed_band,
    "patch-calibration": Bench.bleed_band,
    "swatch-calibration": Bench.bleed_band,
    "swatch-bleed": Bench.bleed_band,
    "bleed-location": Bench.bleed_probe,
    "bleed-point": Bench.bleed_probe,
    "adopted-reading": Bench.bleed_probe,
    "gray-chart": Bench.gray_chart,
    "highlight": Bench.highlights,
    "neutral": Bench.neutral,
    "defects": Bench.defects,
    "defect-persistence": Bench.persistence,
    "edge-target": Bench.edge_target,
    "detail-sweep": Bench.detail_sweep,
    "press": Bench.print_proof,
    "trim-probe": Bench.trim_probe,
    "staircase": Bench.ladder,
    "rail": Bench.rail,
    "angle-pixels": Bench.angular_pixels,
    "motion-amplitude": Bench.amplitude,
    "contact": Bench.contact,
    "blink": Bench.blink,
    "capture-check": Bench.exposure,
    "capture-sweep": Bench.exposure_stack,
    "phase-strip": Bench.phase_strip,
    "flat-check": Bench.flat_inspect,
    "flat-correct": Bench.flat_preview,
    "flat-pixel": Bench.flat_probe,
    "color-shift": Bench.color_check,
    "color-sweep": Bench.color_series,
    "strip": Bench.ribbon,
    "cut-edge": Bench.cut_edge,
    "bars": Bench.bar_target,
    "bars-sweep": Bench.bar_series,
    "saved-compare": Bench.retained,
}


def adopt(library: Library, board_id: str, state: dict) -> dict:
    board = None
    if "source_settings" in state:
        source = state["source_settings"]
        board = library.set_source_settings(board_id, source["source_id"], **source["changes"])
        for extra in state.get("also_source_settings", []):
            board = library.set_source_settings(board_id, extra["source_id"], **extra["changes"])
    if "place" in state:
        selected = state["place"]
        placement = selected["record"].copy()
        placement["plane_id"] = selected["plane_id"]
        library.set_placement(board_id, selected["source_id"], placement)
        return library.board(board_id)
    if "adopt" in state:
        return library.set_settings(board_id, **state["adopt"])
    if board is not None:
        return board
    raise InputError("There is no new bench setting to adopt from this reading.")
