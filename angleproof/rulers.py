"""Calibrate physical print dimensions from several supported ruler spans."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import nearest, scale_from_ruler
from .imaging import InputError, elements, line_steps, number, point, segment
from .library import Original, Reading


@dataclass(frozen=True, slots=True)
class Span:
    record: dict
    support_fraction: float

    @property
    def length(self) -> float:
        return self.record["length_px"]

    @property
    def mm(self) -> float:
        return self.record["span_mm"]

    @property
    def ratio(self) -> float:
        return self.record["px_per_mm"]


def _read_span(source: Original, value: object, ordinal: int) -> Span:
    raw = elements(value, f"ruler span {ordinal}", 5, 5)
    start = point(raw[:2], f"ruler span {ordinal} start")
    end = point(raw[2:4], f"ruler span {ordinal} end")
    record = scale_from_ruler(start, end, raw[4], *source.frame.size)
    x, y, _ = line_steps(start, end)
    _, count = nearest(source.frame.rgb, source.frame.valid, x, y)
    return Span(record, float(count.mean()))


def _fit(active: list[Span]) -> float:
    # Distances are measured in pixels. Fitting x = scale · mm weights longer gauge spans naturally.
    return sum(item.mm * item.length for item in active) / sum(item.mm**2 for item in active)


def _ratio_error(span: Span, scale: float) -> float:
    return 100 * (span.ratio / scale - 1)


def multispan(
    source: Original, raw: object, percent: float, minimum_coverage: float,
) -> Reading:
    versions = elements(raw, "ruler spans", 2, 12)
    spans = [_read_span(source, value, index + 1) for index, value in enumerate(versions)]
    supported = [span for span in spans if span.support_fraction >= minimum_coverage]
    if len(supported) < 2:
        raise InputError("At least two ruler spans must have the requested original-pixel support.")
    ratios = np.array([item.ratio for item in supported])
    # Start with the actual majority scale; one wrong reading cannot give itself extra weight by being long.
    candidate = float(np.median(ratios))
    retained = [item for item in supported if abs(_ratio_error(item, candidate)) <= percent]
    scale = _fit(retained) if len(retained) >= 2 else None
    if scale is not None:
        retained = [item for item in retained if abs(_ratio_error(item, scale)) <= percent]
        scale = _fit(retained) if len(retained) >= 2 else None
    result = Reading("ruler-spans", "Calibrated scale from several ruler spans")
    result.include(source)
    result.fields = {
        "spans": len(spans), "supported_spans": len(supported),
        "retained_spans": len(retained) if scale else 0,
        "candidate_px_per_mm": round(candidate, 8), "px_per_mm": round(scale, 8) if scale else None,
        "deviation_limit_percent": percent, "minimum_original_support": minimum_coverage,
    }
    result.scope = {"source_id": source.id}
    for index, span in enumerate(spans, 1):
        record = span.record
        ratio_delta = _ratio_error(span, scale or candidate)
        is_used = scale is not None and span in retained
        if is_used:
            status = "Included"
        elif span.support_fraction < minimum_coverage:
            status = "Missing original pixels"
        else:
            status = "Outside scale tolerance"
        result.rows.append({
            "span": index, **record, "opaque_fraction": round(span.support_fraction, 7),
            "distance_scale_error_percent": round(ratio_delta, 7), "decision": status,
        })
        result.marks.append(segment(tuple(record["start"]), tuple(record["end"]),
                                    f"{index}: {span.mm:g} mm", "teal" if is_used else "orange"))
    if scale is not None:
        longest = max(retained, key=lambda sample: sample.mm)
        adopted = {
            **longest.record, "px_per_mm": scale, "source_id": source.id,
            "fit_spans": [
                {**item.record, "opaque_fraction": item.support_fraction,
                 "error_percent": _ratio_error(item, scale)} for item in retained
            ],
        }
        result.state["source_settings"] = {"source_id": source.id, "changes": {"calibration": adopted}}
    else:
        result.hints.append("At least two surviving spans must agree to adopt this scale.")
    return result
