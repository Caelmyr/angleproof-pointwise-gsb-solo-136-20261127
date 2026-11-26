"""External evidence packages for original files and already saved measurements."""

from __future__ import annotations

import csv
import hashlib
import json
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from werkzeug.utils import secure_filename

from .imaging import InputError
from .library import Library, Reading

MAX_ZIP_BYTES = 72 * 1024 * 1024
PORTABLE_SOURCES = {
    "image_format", "original_mode", "role", "angle", "width", "height", "digest", "placement", "filename",
}


def print_json(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf8")


def _table_cell(item: Any) -> Any:
    if item is None:
        return ""
    if isinstance(item, (dict, list)):
        return json.dumps(item, ensure_ascii=False, separators=(",", ":"))
    if isinstance(item, str) and item.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
        return "'" + item
    return item


def to_csv(rows: list[dict]) -> bytes:
    table = StringIO(newline="")
    column_order = list(dict.fromkeys(key for item in rows for key in item))
    if not column_order:
        raise InputError("This reading has no tabular data.")
    out = csv.DictWriter(table, fieldnames=column_order)
    out.writeheader()
    for row in rows:
        out.writerow({key: _table_cell(value) for key, value in row.items()})
    return table.getvalue().encode("utf-8-sig")


def _basename(name: str, fallback: str) -> str:
    return secure_filename(name) or fallback


def _verify_original(path: Path, expected: str) -> None:
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise InputError("One original has changed on disk. The package was not created.")


def evidence(
    library: Library, board_id: str, selected: list[str], include_originals: bool,
) -> tuple[str, bytes]:
    if not 1 <= len(selected) <= 12:
        raise InputError("Select 1 to 12 retained readings for an evidence package.")
    if len(selected) != len(set(selected)):
        raise InputError("Select each reading only once.")
    board = library.board(board_id)
    records = [library.reading(board_id, key) for key in selected]
    source_ids = list(dict.fromkeys(source for row in records for source in row["original_ids"]))
    overhead = sum(len(print_json(row)) + 2_000 for row in records)
    size = sum(row["bytes"] for row in records) + overhead
    manifest = {
        "schema": "angleproof-reading-evidence-v1",
        "board": {"name": board["name"], "sample": board["sample"], "note": board["note"]},
        "original_bytes_included": include_originals,
        "originals": [],
        "reading_index": [],
    }
    originals: list[tuple[Path, str, str]] = []
    for key in source_ids:
        native, row = library.source_content(board_id, key, oriented=False)
        safe_name = _basename(row["filename"], "original-file")
        prefix = f"originals/{key}-{safe_name}"
        manifest["originals"].append({
            "id": key, "name": row["name"], "retained_byte_count": row["bytes"],
            **{field: row[field] for field in PORTABLE_SOURCES},
            "path": prefix if include_originals else None,
        })
        if include_originals:
            size += row["bytes"]
            originals.append((native, prefix, row["digest"]))
    if size > MAX_ZIP_BYTES:
        raise InputError("Select fewer readings or export without original bytes. The package limit is 72 MiB.")
    output = BytesIO()
    with ZipFile(output, mode="w", compression=ZIP_DEFLATED, compresslevel=5) as package:
        for native, prefix, digest in originals:
            _verify_original(native, digest)
            package.write(native, prefix)
        for row in records:
            identity = row["id"]
            stem = f"readings/{identity}-{_basename(row['name'], row['kind'])}"
            package.writestr(f"{stem}/reading.json", print_json(row))
            if row["body"]["rows"]:
                package.writestr(f"{stem}/readings.csv", to_csv(row["body"]["rows"]))
            artifacts = []
            for name in row["artifacts"]:
                native = library.artifact(board_id, identity, name)
                prefix = f"{stem}/{name}"
                package.write(native, prefix)
                artifacts.append(prefix)
            manifest["reading_index"].append({
                "id": identity, "kind": row["kind"], "name": row["name"],
                "created": row["created"], "data": f"{stem}/reading.json", "evidence_paths": artifacts,
            })
        package.writestr("manifest.json", print_json(manifest))
    name = _basename(board["name"], "angleproof") + "-evidence.zip"
    return name, output.getvalue()


def _matching_fields(first: dict, second: dict) -> tuple[list[dict], list[str]]:
    comparable = []
    options_changed = []
    titles = ("name", "kind", "scope", "originals", "hints", "marks", "rows", "artifacts")
    for key in titles:
        if first.get(key) != second.get(key):
            options_changed.append(key)
    keys = sorted(first["fields"].keys() & second["fields"].keys())
    for key in keys:
        a = first["fields"][key]
        b = second["fields"][key]
        if isinstance(a, bool) or isinstance(b, bool):
            continue
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            comparable.append({"metric": key, "first": a, "second": b, "change": round(b - a, 8)})
    return comparable, options_changed


def compare_saved(library: Library, board_id: str, a: str, b: str) -> Reading:
    if a == b:
        raise InputError("Choose two different saved readings.")
    earlier = library.reading(board_id, a)
    later = library.reading(board_id, b)
    if earlier["kind"] != later["kind"]:
        raise InputError("Only readings from the same tool have matching measurements.")
    fields, changed_elements = _matching_fields(earlier["body"], later["body"])
    result = Reading("saved-compare", "Saved reading comparison")
    result.fields = {
        "first": earlier["name"], "second": later["name"],
        "matching_kind": earlier["kind"],
        "identical_input_originals": earlier["original_ids"] == later["original_ids"],
        "changed_metadata_fields": changed_elements,
    }
    result.rows = fields
    result.originals = list({item["id"]: item for reading in (earlier, later)
                             for item in reading["body"]["originals"]}.values())
    result.scope = {"reading_ids": [a, b]}
    result.state = {"comparison": {"first": a, "second": b}}
    result.hints.append("Deltas use the saved values. Review changed metadata before comparing their physical meaning.")
    return result
