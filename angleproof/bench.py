"""Read the adopted bench state and route operator inputs into image tools."""

from __future__ import annotations

from typing import Callable

from . import bars, calibration, color, duopress, geometry, interlace
from . import angular, archive, bleed, coverage, defects, density, edges, inspection, light, observe, optics, playback, press, rulers, target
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
        adopted = self.board["zones"]
        if adopted is None:
            raise InputError("Adopt a readable-angle reading on the board first.")
        return angular.zone_review(source, self.capture_list(), adopted, self.data.get("angle", 0),
                                   self.pixel_location())

    def bleed(self) -> Reading:
        plane, photo = self.plane(), self.auxiliary()
        return bleed.analyze(plane, photo, self.references(limit=4), self.field(plane),
                             self.count("intended", 1, 1, 4), self.data)

    def bleed_sweep(self) -> Reading:
        plane = self.plane()
        return bleed.sweep(plane, self.capture_list(15), self.references(limit=4), self.field(plane),
                           self.count("intended", 1, 1, 4), self.data)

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
        if any(self.data.get(key) for key in (
            "back", "back_source", "back_source_id", "back_id", "back_original", "reverse", "verso",
        )) or self.data.get("duo") is True \
                or self.data.get("mode") in ("duo", "back-to-back", "common-trim"):
            return self.duo_press()
        source = self.active()
        return press.print_original(source, self.field(source), self.scale(source), self.lens(optional=True),
                                    self.data)

    def duo_press(self) -> Reading:
        data = self.data

        def first(keys, default=None):
            for key in keys:
                if data.get(key) is not None:
                    return data[key]
            return default

        def source_identity(value):
            if isinstance(value, dict):
                return value.get("source") or value.get("source_id") or value.get("id")
            return value

        front_id = source_identity(first((
            "front", "front_source", "front_source_id", "front_id", "front_original",
            "obverse", "face_source", "first", "first_source",
        )))
        back_id = source_identity(first((
            "back", "back_source", "back_source_id", "back_id", "back_original",
            "reverse", "verso", "rear_source", "second", "second_source",
        )))
        front = self.original(front_id) if front_id else self.active()
        if back_id:
            back = self.original(back_id)
        else:
            scans = [item["id"] for item in self.board["sources"] if item["role"] in ("scan", "target")]
            other = next((item for item in scans if item != front.id), None)
            if other is None:
                raise InputError("Choose two distinct flat scans for the back-to-back proof.")
            back = self.original(other)
        if front.id == back.id:
            raise InputError("Choose distinct front and back originals.")

        width_value = first((
            "width_mm", "finished_width_mm", "product_width_mm", "trim_width_mm",
            "finished_width", "product_width", "width",
        ), 100.0)
        width = number(width_value, "finished width", 1.0, 2000.0)

        front_calibration = first(("front_calibration", "front_ruler", "front_scale"))
        if not isinstance(front_calibration, dict):
            front_calibration = self.scale(front)
        back_calibration = first(("back_calibration", "back_ruler", "back_scale"))
        if not isinstance(back_calibration, dict):
            back_calibration = self.scale(back)
        tolerance_value = first((
            "seam_center_tolerance_mm", "seam_tolerance_mm", "seam_center_error_mm",
            "seam_error_mm", "center_error_mm", "center_tolerance_mm",
            "seam_center_allowance_mm", "tolerance_mm", "seam_tolerance",
        ))
        if tolerance_value is not None:
            tolerance = number(tolerance_value, "seam-center error", 0.0, 50.0)
        else:
            tolerance_px = first((
                "seam_center_tolerance_px", "seam_tolerance_px", "seam_center_error_px",
                "seam_error_px", "tolerance_px",
            ))
            if tolerance_px is not None:
                if not front_calibration:
                    raise InputError("Adopt a front ruler before converting a pixel seam error.")
                tolerance = number(tolerance_px, "seam-center error in pixels", 0.0, 5000) / front_calibration["px_per_mm"]
            else:
                tolerance = number(data.get("tolerance", 0.2), "seam-center error", 0.0, 50.0)

        front_lens_value = first(("front_lens", "front_lens_model", "face_lens", "obverse_lens"))
        back_lens_value = first(("back_lens", "back_lens_model", "reverse_lens", "verso_lens"))
        front_lens = Lens.read(front_lens_value) if front_lens_value is not None else self.lens(front, optional=True)
        back_lens = Lens.read(back_lens_value) if back_lens_value is not None else self.lens(back, optional=True)
        for prefix, lens_value in (("front", front_lens_value), ("back", back_lens_value)):
            if isinstance(lens_value, dict) and lens_value.get("seam_phase") is not None:
                data.setdefault(f"{prefix}_seam_phase", lens_value["seam_phase"])

        front_geo = duopress.build_side("front", front, front_calibration, front_lens, data)
        back_geo = duopress.build_side("back", back, back_calibration, back_lens, data)

        range_mm_value = first((
            "front_start_range_mm", "front_start_limits_mm", "start_range_mm",
            "front_range_mm", "knife_range_mm", "front_knife_range_mm",
            "front_cut_range_mm", "allowable_start_range_mm", "allowed_start_range_mm",
            "front_knife_start_range_mm", "start_limits_mm", "front_start_bounds_mm",
            "front_knife_bounds_mm", "allowable_front_range_mm",
        ))
        front_range_mm = None
        if range_mm_value is not None:
            front_range_mm = duopress._pair(range_mm_value, "front first-knife range")
        else:
            range_px_value = first((
                "front_start_range_px", "front_start_range", "front_range",
                "knife_range", "front_knife_range", "start_range",
                "front_start_bounds", "front_knife_bounds", "front_cut_bounds",
            ))
            if range_px_value is not None:
                x0, x1 = duopress._pair(range_px_value, "front first-knife pixel range")
                front_range_mm = (front_geo.x_to_t(x0), front_geo.x_to_t(x1))
            else:
                lo = first(("front_start_min_mm", "start_min_mm", "front_knife_min_mm"))
                hi = first(("front_start_max_mm", "start_max_mm", "front_knife_max_mm"))
                if lo is not None and hi is not None:
                    front_range_mm = (number(lo, "front start minimum", -2000, 2000),
                                      number(hi, "front start maximum", -2000, 2000))

        shift_range_value = first((
            "back_shift_range_mm", "shift_range_mm", "clamp_range_mm", "fixture_range_mm",
        ))
        if shift_range_value is not None:
            shift_bounds = duopress._pair(shift_range_value, "back clamp traverse range")
        else:
            limit_value = first((
                "back_shift_limit_mm", "max_back_shift_mm", "back_travel_mm",
                "clamp_travel_mm", "clamp_limit_mm", "fixture_travel_mm",
                "back_clamp_limit_mm", "shift_limit_mm", "max_shift_mm",
                "back_clamp_shift_limit_mm", "fixture_limit_mm", "back_clamp_travel_mm",
                "clamp_movement_limit_mm",
            ))
            if limit_value is None:
                limit_px = first(("back_shift_limit_px", "max_back_shift_px", "clamp_travel_px"))
                limit = abs(number(limit_px, "back clamp travel", 0.000001, 100000)) / back_geo.px_per_mm if limit_px is not None else 10_000.0
            else:
                limit = abs(number(limit_value, "back clamp travel limit", 0.0, 5000.0))
            home_value = first((
                "back_shift_home_mm", "current_back_shift_mm", "back_shift_origin_mm", "fixture_home_mm",
            ))
            home = number(home_value, "back shift home", -5000, 5000) if home_value is not None else 0.0
            shift_bounds = (home - limit, home + limit)

        pattern_value = first(("pattern", "front_field", "protected_field"))
        if pattern_value is not None:
            pattern = rect(pattern_value, front.frame.width, front.frame.height, "front pattern")
        else:
            pattern = self.field(front, "field")

        result = duopress.solve_reading(
            front_geo, back_geo, width_mm=width, tolerance_mm=tolerance,
            front_start_range_mm=front_range_mm, shift_bounds_mm=shift_bounds,
            pattern=pattern, options=data,
        )
        if result.state.get("adopt", {}).get("zones"):
            existing_zones = self.board.get("zones") if isinstance(self.board.get("zones"), dict) else {}
            duo_plan = result.state["adopt"]["zones"]["duo_trim"]
            result.state["adopt"]["zones"] = {**existing_zones, "duo_trim": duo_plan}
        if not result.fields.get("feasible") and self.data.get("strict_infeasible") is True:
            details = result.fields.get("reasons") or [result.fields.get("reason", "No feasible shared trim position.")]
            raise InputError(" ".join(str(item) for item in details if item))
        return result

    def trim_probe(self) -> Reading:
        if self.data.get("source") is None and self.data.get("front"):
            source = self.original(self.data["front"])
        else:
            source = self.active()
        x, y = self.pixel_location()

        duo_plan = None
        field_setting = self.adopted(source, "field")
        if isinstance(field_setting, dict) and isinstance(field_setting.get("duo_trim"), dict):
            candidate = field_setting["duo_trim"]
            if candidate.get("front_source_id") == source.id:
                duo_plan = candidate
        if duo_plan is None:
            zones = self.board.get("zones") if isinstance(self.board, dict) else None
            candidate = (zones or {}).get("duo_trim") if isinstance(zones, dict) else None
            if isinstance(candidate, dict) and candidate.get("front_source_id") == source.id:
                duo_plan = candidate
        if duo_plan is None and isinstance(self.data.get("duo_trim"), dict):
            candidate = self.data["duo_trim"]
            if candidate.get("front_source_id") in (None, source.id):
                duo_plan = candidate

        if duo_plan is not None:
            back = self.original(duo_plan["back_source_id"])
            return duopress.probe_adopted(duo_plan, source, back, (x, y))

        return press.dimension_probe(
            source, self.field(source), (x, y), self.scale(source), self.lens(optional=True),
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
        if method is None:
            raise InputError("Choose a reading tool.")
        result = method(self)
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
    "gray-chart": Bench.gray_chart,
    "highlight": Bench.highlights,
    "neutral": Bench.neutral,
    "defects": Bench.defects,
    "defect-persistence": Bench.persistence,
    "edge-target": Bench.edge_target,
    "detail-sweep": Bench.detail_sweep,
    "press": Bench.print_proof,
    "actual-size-proof": Bench.print_proof,
    "duo-press": Bench.duo_press,
    "press-duo": Bench.duo_press,
    "duo-trim": Bench.duo_press,
    "dual-press": Bench.duo_press,
    "dual-trim": Bench.duo_press,
    "back-to-back-press": Bench.duo_press,
    "b2b-press": Bench.duo_press,
    "b2b-trim": Bench.duo_press,
    "front-back-proof": Bench.duo_press,
    "back-to-back": Bench.duo_press,
    "back-to-back-proof": Bench.duo_press,
    "back-to-back-trim": Bench.duo_press,
    "back-proof": Bench.duo_press,
    "backside-trim": Bench.duo_press,
    "common-trim": Bench.duo_press,
    "shared-trim": Bench.duo_press,
    "shared-knives": Bench.duo_press,
    "paired-press": Bench.duo_press,
    "paired-trim": Bench.duo_press,
    "twin-trim": Bench.duo_press,
    "flip-proof": Bench.duo_press,
    "flip-trim": Bench.duo_press,
    "duplex-trim": Bench.duo_press,
    "double-sided-proof": Bench.duo_press,
    "double-sided-trim": Bench.duo_press,
    "two-sided-trim": Bench.duo_press,
    "two-up-trim": Bench.duo_press,
    "trim-probe": Bench.trim_probe,
    "duo-probe": Bench.trim_probe,
    "dual-probe": Bench.trim_probe,
    "back-to-back-probe": Bench.trim_probe,
    "common-trim-probe": Bench.trim_probe,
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


for _alias in (
    "common_trim", "plan_common_trim", "back_to_back", "back_to_back_proof",
    "dual_press", "duo_proof", "paired_proof", "shared_trim",
):
    setattr(Bench, _alias, Bench.duo_press)
for _alias in ("duo_probe", "dual_probe", "back_to_back_probe", "common_trim_probe"):
    setattr(Bench, _alias, Bench.trim_probe)


def adopt(library: Library, board_id: str, state: dict) -> dict:
    board = None
    if "source_settings" in state:
        source = state["source_settings"]
        board = library.set_source_settings(board_id, source["source_id"], **source["changes"])
    if "place" in state:
        selected = state["place"]
        placement = selected["record"].copy()
        placement["plane_id"] = selected["plane_id"]
        library.set_placement(board_id, selected["source_id"], placement)
        return library.board(board_id)
    if "adopt" in state:
        board = library.set_settings(board_id, **state["adopt"])
    if state.get("activate_source"):
        library.active_source(board_id, state["activate_source"])
        return library.board(board_id)
    if board is not None:
        return board
    raise InputError("There is no new bench setting to adopt from this reading.")
