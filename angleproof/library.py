"""Local board library, immutable originals, and saved reading records."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterator
from uuid import uuid4

from werkzeug.utils import secure_filename

from .geometry import Placement
from .imaging import Frame, InputError, angular_number, decode, label, to_png

SOURCE_SETTINGS = {
    "calibration", "lens", "field", "bleed", "band_bleed", "bleed_band",
    "bleed_calibration", "crosstalk", "leak",
}
ROLE_NAMES = {"target", "scan", "photo", "reference", "glare", "black", "flat"}
ID_PATTERN = re.compile(r"[a-f0-9]{16}")
MAX_BOARDS = 80
MAX_SOURCES = 48
MAX_READINGS = 96
MAX_BOARD_BYTES = 140 * 1024 * 1024
MAX_READING_BYTES = 24 * 1024 * 1024

_SCHEMA = """
CREATE TABLE IF NOT EXISTS board(
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    sample TEXT,
    created TEXT NOT NULL,
    active TEXT,
    calibration TEXT,
    lens TEXT,
    field TEXT,
    zones TEXT,
    updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS source(
    id TEXT PRIMARY KEY,
    board_id TEXT NOT NULL REFERENCES board(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    filename TEXT NOT NULL,
    role TEXT NOT NULL,
    angle REAL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    image_format TEXT NOT NULL,
    original_mode TEXT NOT NULL,
    bytes INTEGER NOT NULL,
    digest TEXT NOT NULL,
    placement TEXT,
    created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS source_setting(
    source_id TEXT NOT NULL REFERENCES source(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK(kind IN ('calibration','lens','field','bleed','band_bleed','bleed_band','bleed_calibration','crosstalk','leak')),
    record TEXT NOT NULL,
    updated TEXT NOT NULL,
    PRIMARY KEY(source_id, kind)
);
CREATE TABLE IF NOT EXISTS board_setting(
    board_id TEXT NOT NULL REFERENCES board(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    updated TEXT NOT NULL,
    PRIMARY KEY(board_id, key)
);
CREATE TABLE IF NOT EXISTS reading(
    id TEXT PRIMARY KEY,
    board_id TEXT NOT NULL REFERENCES board(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    created TEXT NOT NULL,
    original_ids TEXT NOT NULL,
    state TEXT NOT NULL,
    body TEXT NOT NULL,
    artifacts TEXT NOT NULL,
    bytes INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_source_board ON source(board_id,role,angle,created);
CREATE INDEX IF NOT EXISTS idx_reading_board ON reading(board_id,kind,created);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _id() -> str:
    return uuid4().hex[:16]


def _json(value: object) -> str:
    return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def _read_json(item: str | None) -> object:
    return json.loads(item) if item is not None else None


def _identifier(value: str, name: str) -> str:
    if not isinstance(value, str) or ID_PATTERN.fullmatch(value) is None:
        raise InputError(f"Choose a valid {name}.")
    return value


def _write_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".part-", delete=False) as temporary:
        tmp = Path(temporary.name)
        temporary.write(data)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _public_source(row: sqlite3.Row) -> dict:
    record = dict(row)
    record["placement"] = _read_json(record["placement"])
    return record


def _public_board(row: sqlite3.Row) -> dict:
    record = dict(row)
    for key in ("calibration", "lens", "field", "zones"):
        record[key] = _read_json(record[key])
    return record


def _public_reading(row: sqlite3.Row, detailed: bool) -> dict:
    record = dict(row)
    for key in ("original_ids", "artifacts"):
        record[key] = json.loads(record[key])
    if detailed:
        record["state"] = json.loads(record["state"])
        record["body"] = json.loads(record["body"])
    else:
        del record["state"]
        del record["body"]
    return record


@dataclass(frozen=True, slots=True)
class Original:
    metadata: dict
    frame: Frame

    @property
    def id(self) -> str:
        return self.metadata["id"]

    @property
    def angle(self) -> float | None:
        return self.metadata["angle"]

    @property
    def role(self) -> str:
        return self.metadata["role"]

    @property
    def name(self) -> str:
        return self.metadata["name"]

    @property
    def placement(self) -> Placement:
        return Placement.from_record(self.metadata["placement"])

    def evidence(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role,
            "angle": self.angle,
            "digest": self.metadata["digest"],
            "width": self.frame.width,
            "height": self.frame.height,
            "placement": self.metadata["placement"],
        }


@dataclass(slots=True)
class Reading:
    kind: str
    name: str
    fields: dict = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)
    marks: list[dict] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)
    files: dict[str, bytes] = field(default_factory=dict)
    originals: list[dict] = field(default_factory=list)
    scope: dict = field(default_factory=dict)
    state: dict = field(default_factory=dict)

    def view(self) -> dict:
        return {
            "kind": self.kind,
            "name": self.name,
            "fields": self.fields,
            "rows": self.rows,
            "marks": self.marks,
            "hints": self.hints,
            "artifacts": list(self.files),
            "originals": self.originals,
            "scope": self.scope,
        }

    def include(self, *sources: Original) -> None:
        seen = {source["id"] for source in self.originals}
        for source in sources:
            if source.id not in seen:
                self.originals.append(source.evidence())
                seen.add(source.id)


class Library:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "bench.sqlite3"
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(_SCHEMA)
            self._migrate(connection)

    @staticmethod
    def _migrate(db: sqlite3.Connection) -> None:
        setting_sql = db.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='source_setting'",
        ).fetchone()
        if setting_sql is not None and "band_bleed" not in (setting_sql[0] or ""):
            db.execute("ALTER TABLE source_setting RENAME TO source_setting_legacy")
            db.executescript(_SCHEMA)
            db.execute(
                "INSERT INTO source_setting(source_id, kind, record, updated) "
                "SELECT source_id, kind, record, updated FROM source_setting_legacy",
            )
            db.execute("DROP TABLE source_setting_legacy")
            db.commit()

    @contextmanager
    def connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db, timeout=8)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _get_board(self, db: sqlite3.Connection, board_id: str) -> sqlite3.Row:
        _identifier(board_id, "board")
        board = db.execute("SELECT * FROM board WHERE id=?", (board_id,)).fetchone()
        if board is None:
            raise InputError("This board does not exist.")
        return board

    def _get_source(self, db: sqlite3.Connection, board_id: str, source_id: str) -> sqlite3.Row:
        _identifier(board_id, "board")
        _identifier(source_id, "original")
        source = db.execute(
            "SELECT * FROM source WHERE board_id=? AND id=?", (board_id, source_id),
        ).fetchone()
        if source is None:
            raise InputError("This original is unavailable in the selected board.")
        return source

    def _get_reading(self, db: sqlite3.Connection, board_id: str, reading_id: str) -> sqlite3.Row:
        _identifier(board_id, "board")
        _identifier(reading_id, "reading")
        reading = db.execute(
            "SELECT * FROM reading WHERE board_id=? AND id=?", (board_id, reading_id),
        ).fetchone()
        if reading is None:
            raise InputError("This reading is unavailable in the selected board.")
        return reading

    def _with_settings(self, db: sqlite3.Connection, row: sqlite3.Row) -> dict:
        result = _public_source(row)
        settings = db.execute(
            "SELECT kind,record,updated FROM source_setting WHERE source_id=?",
            (row["id"],),
        )
        result["settings"] = {
            entry["kind"]: {"value": _read_json(entry["record"]), "adopted_at": entry["updated"]}
            for entry in settings
        }
        return result

    def _persist_source_settings(
        self, db: sqlite3.Connection, source_id: str, settings: dict[str, dict],
    ) -> None:
        if not settings or not set(settings).issubset(SOURCE_SETTINGS):
            raise InputError("Choose a valid ruler, lens model, or image field to adopt.")
        stamp = _now()
        for kind, value in settings.items():
            db.execute(
                "INSERT INTO source_setting(source_id,kind,record,updated) VALUES(?,?,?,?)"
                " ON CONFLICT(source_id,kind) DO UPDATE SET record=excluded.record,updated=excluded.updated",
                (source_id, kind, _json(value), stamp),
            )

    def set_source_settings(self, board_id: str, source_id: str, **settings: dict) -> dict:
        with self.connect(write=True) as db:
            self._get_source(db, board_id, source_id)
            for key, record in settings.items():
                if not isinstance(record, dict) or record.get("source_id", source_id) != source_id:
                    raise InputError(f"The adopted {key} belongs to a different original.")
            self._persist_source_settings(db, source_id, settings)
            db.execute("UPDATE board SET updated=? WHERE id=?", (_now(), board_id))
        return self.board(board_id)

    def boards(self) -> list[dict]:
        with self.connect() as db:
            boards = db.execute(
                "SELECT board.*, (SELECT count(*) FROM source WHERE board_id=board.id) AS photos,"
                " (SELECT count(*) FROM reading WHERE board_id=board.id) AS readings"
                " FROM board ORDER BY updated DESC, id DESC",
            )
            return [_public_board(row) for row in boards]

    def board(self, board_id: str) -> dict:
        with self.connect() as db:
            record = _public_board(self._get_board(db, board_id))
            sources = db.execute(
                "SELECT * FROM source WHERE board_id=? ORDER BY"
                " CASE role WHEN 'target' THEN 0 WHEN 'scan' THEN 1 WHEN 'photo' THEN 2 ELSE 3 END,"
                " angle, created, id",
                (board_id,),
            )
            record["sources"] = [self._with_settings(db, row) for row in sources]
            extra_settings = db.execute(
                "SELECT key,value FROM board_setting WHERE board_id=?", (board_id,),
            ).fetchall()
            for entry in extra_settings:
                record[entry["key"]] = _read_json(entry["value"])
            readings = db.execute(
                "SELECT * FROM reading WHERE board_id=? ORDER BY created DESC, id DESC",
                (board_id,),
            )
            record["readings"] = [_public_reading(row, False) for row in readings]
        return record

    def _insert_board(self, db: sqlite3.Connection, name: str, note: str, sample: str | None) -> str:
        count = db.execute("SELECT count(*) FROM board").fetchone()[0]
        if count >= MAX_BOARDS:
            raise InputError(f"This library already has {MAX_BOARDS} boards.")
        new_id = _id()
        stamp = _now()
        db.execute(
            "INSERT INTO board(id,name,note,sample,created,updated) VALUES (?,?,?,?,?,?)",
            (new_id, name, note, sample, stamp, stamp),
        )
        return new_id

    def create_board(self, name: object, note: object = None) -> dict:
        display_name = label(name, "Untitled proof")
        display_note = label(note, "", 500)
        with self.connect(write=True) as db:
            new_id = self._insert_board(db, display_name, display_note, None)
        return self.board(new_id)

    def change_board(self, board_id: str, title: object, note: object) -> dict:
        with self.connect(write=True) as db:
            record = self._get_board(db, board_id)
            db.execute(
                "UPDATE board SET name=?,note=?,updated=? WHERE id=?",
                (label(title, record["name"]), label(note, record["note"], 500), _now(), board_id),
            )
        return self.board(board_id)

    def _original_path(self, board_id: str, source_id: str, oriented: bool) -> Path:
        return self.root / "boards" / board_id / "originals" / source_id / ("pixels.png" if oriented else "file")

    def _artifact_path(self, board_id: str, reading_id: str, name: str) -> Path:
        return self.root / "boards" / board_id / "readings" / reading_id / name

    def _insert_source(
        self,
        db: sqlite3.Connection,
        board_id: str,
        original: bytes,
        image: Frame,
        *,
        filename: str,
        name: str,
        role: str,
        angle: float | None,
        placement: dict | None = None,
    ) -> str:
        count, current = db.execute(
            "SELECT count(*),coalesce(sum(bytes),0) FROM source WHERE board_id=?", (board_id,),
        ).fetchone()
        if count >= MAX_SOURCES or current + len(original) > MAX_BOARD_BYTES:
            raise InputError("A board can contain at most 48 originals and 140 MiB of original files.")
        source_id = _id()
        stamp = _now()
        digest = hashlib.sha256(original).hexdigest()
        _write_file(self._original_path(board_id, source_id, False), original)
        _write_file(self._original_path(board_id, source_id, True), to_png(image.rgba))
        db.execute(
            "INSERT INTO source VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (source_id, board_id, name, filename, role, angle, image.width, image.height, image.format,
             image.mode, len(original), digest, _json(placement) if placement else None, stamp),
        )
        db.execute(
            "UPDATE board SET active=COALESCE(active,?),updated=? WHERE id=?",
            (source_id, stamp, board_id),
        )
        return source_id

    @staticmethod
    def _angle(role: str, value: object) -> float | None:
        if not isinstance(role, str) or role not in ROLE_NAMES:
            raise InputError("Choose an original role.")
        if role != "photo":
            return None
        if value is None or value == "":
            raise InputError("Capture photographs need their signed angle in degrees.")
        return angular_number(value, "capture angle")

    def add_source(
        self,
        board_id: str,
        data: bytes,
        filename: str,
        name: object,
        role: str,
        angle: object,
    ) -> dict:
        angle = self._angle(role, angle)
        filename = secure_filename(filename)[:140] or "original-image"
        name = label(name, Path(filename).stem)
        image = decode(data)
        with self.connect(write=True) as db:
            self._get_board(db, board_id)
            source_id = self._insert_source(
                db, board_id, data, image, filename=filename, name=name, role=role, angle=angle,
            )
            return self._with_settings(db, self._get_source(db, board_id, source_id))

    def add_sample(self, sample_name: str, sample: dict, folder: Path) -> dict:
        # Decode all sample originals before opening the transaction.
        prepared = []
        for identity in sample["images"]:
            data = (folder / identity["file"]).read_bytes()
            prepared.append((identity, data, decode(data)))
        with self.connect(write=True) as db:
            board_id = self._insert_board(db, sample["title"], sample["note"], sample_name)
            sources = {}
            for identity, data, image in prepared:
                placement = identity.get("placement")
                if placement:
                    placement = {**placement, "plane_id": sources[sample["active"]]}
                sources[identity["key"]] = self._insert_source(
                    db, board_id, data, image, filename=identity["file"], name=identity["name"],
                    role=identity["role"], angle=self._angle(identity["role"], identity.get("angle")),
                    placement=placement,
                )
            active = sources[sample["active"]]
            initial = sample["settings"]
            for identity in sample["images"]:
                if identity["role"] not in {"target", "reference", "scan"}:
                    continue
                source_id = sources[identity["key"]]
                presets = {kind: {**value, "source_id": source_id}
                           for kind, value in initial.items() if kind in SOURCE_SETTINGS}
                self._persist_source_settings(db, source_id, presets)
            db.execute("UPDATE board SET active=? WHERE id=?", (active, board_id))
        return self.board(board_id)

    def update_source(self, board_id: str, source_id: str, name: object, angle: object) -> dict:
        with self.connect(write=True) as db:
            item = self._get_source(db, board_id, source_id)
            new_angle = self._angle(item["role"], angle) if angle is not None else item["angle"]
            db.execute(
                "UPDATE source SET name=?, angle=? WHERE id=?",
                (label(name, item["name"]), new_angle, source_id),
            )
            db.execute("UPDATE board SET updated=? WHERE id=?", (_now(), board_id))
            return self._with_settings(db, self._get_source(db, board_id, source_id))

    def active_source(self, board_id: str, source_id: str) -> None:
        with self.connect(write=True) as db:
            self._get_source(db, board_id, source_id)
            db.execute("UPDATE board SET active=?,updated=? WHERE id=?", (source_id, _now(), board_id))

    def source(self, board_id: str, source_id: str) -> dict:
        with self.connect() as db:
            return self._with_settings(db, self._get_source(db, board_id, source_id))

    def load(self, board_id: str, source_id: str) -> Original:
        details = self.source(board_id, source_id)
        path = self._original_path(board_id, source_id, True)
        try:
            image = decode(path.read_bytes())
        except (OSError, InputError) as exc:
            raise InputError("The oriented original is unavailable. The retained file can still be downloaded.") from exc
        expected = (details["width"], details["height"])
        if image.size != expected:
            raise InputError("The stored original pixels no longer match their registered dimensions.")
        if image.format != "PNG":
            raise InputError("Restore the oriented PNG before reading this original.")
        return Original(details, image)

    def source_content(self, board_id: str, source_id: str, *, oriented: bool) -> tuple[Path, dict]:
        info = self.source(board_id, source_id)
        path = self._original_path(board_id, source_id, oriented)
        if not path.is_file():
            raise InputError("This file is missing from the local library.")
        return path, info

    def set_placement(self, board_id: str, source_id: str, placement: dict) -> None:
        with self.connect(write=True) as db:
            self._get_source(db, board_id, source_id)
            self._get_source(db, board_id, placement.get("plane_id"))
            db.execute("UPDATE source SET placement=? WHERE id=?", (_json(placement), source_id))
            db.execute("UPDATE board SET updated=? WHERE id=?", (_now(), board_id))

    def set_settings(self, board_id: str, **settings: dict | None) -> dict:
        core = ("calibration", "lens", "field", "zones")
        allowed_extra = {
            "bleed", "band_bleed", "bleed_band", "bleed_calibration", "band_calibration",
            "crosstalk", "crosstalk_band", "strip_bleed", "ribbon_bleed", "leak", "leak_band",
            "leak_calibration", "bleed_ratio", "white_offset", "white_add",
        }
        with self.connect(write=True) as db:
            row = self._get_board(db, board_id)
            unknown = set(settings).difference(core)
            for key in unknown:
                textual = key.lower()
                allowed_pattern = any(
                    token in textual for token in ("bleed", "leak", "crosstalk")
                )
                if key not in allowed_extra and not allowed_pattern:
                    raise ValueError("Invalid bench setting")
            for key in unknown:
                record = settings[key]
                if record is not None and not isinstance(record, (dict, list, str, int, float, bool)):
                    raise InputError("Board settings must be JSON-serializable.")
            data = [_json(settings[k]) if k in settings else row[k] for k in core]
            db.execute(
                "UPDATE board SET calibration=?,lens=?,field=?,zones=?,updated=? WHERE id=?",
                (*data, _now(), board_id),
            )
            stamp = _now()
            for key in unknown:
                value = settings[key]
                if value is None:
                    db.execute("DELETE FROM board_setting WHERE board_id=? AND key=?", (board_id, key))
                else:
                    db.execute(
                        "INSERT INTO board_setting(board_id,key,value,updated) VALUES(?,?,?,?)"
                        " ON CONFLICT(board_id,key) DO UPDATE SET value=excluded.value,updated=excluded.updated",
                        (board_id, key, _json(value), stamp),
                    )
        return self.board(board_id)

    def save(self, board_id: str, reading: Reading, name: object = None) -> dict:
        caption = label(name, reading.name)
        files = {secure_filename(key): value for key, value in reading.files.items()}
        if len(files) != len(reading.files) or "" in files:
            raise ValueError("Artifact names must be distinct filenames")
        size = sum(len(data) for data in files.values())
        state = _json(reading.state)
        body = _json(reading.view())
        if size + len(body.encode("utf8")) > MAX_READING_BYTES:
            raise InputError("This reading exceeds the 24 MiB archive limit.")
        with self.connect(write=True) as db:
            self._get_board(db, board_id)
            count = db.execute(
                "SELECT count(*) FROM reading WHERE board_id=?", (board_id,),
            ).fetchone()[0]
            if count >= MAX_READINGS:
                raise InputError("A board can retain up to 96 saved readings.")
            reading_id = _id()
            for key, data in files.items():
                _write_file(self._artifact_path(board_id, reading_id, key), data)
            db.execute(
                "INSERT INTO reading VALUES (?,?,?,?,?,?,?,?,?,?)",
                (reading_id, board_id, reading.kind, caption, _now(),
                 _json([item["id"] for item in reading.originals]), state, body, _json(list(files)), size),
            )
            db.execute("UPDATE board SET updated=? WHERE id=?", (_now(), board_id))
            return _public_reading(self._get_reading(db, board_id, reading_id), True)

    def reading(self, board_id: str, reading_id: str) -> dict:
        with self.connect() as db:
            return _public_reading(self._get_reading(db, board_id, reading_id), True)

    def artifact(self, board_id: str, reading_id: str, filename: str) -> Path:
        reading = self.reading(board_id, reading_id)
        if filename not in reading["artifacts"]:
            raise InputError("This artifact is not attached to the reading.")
        result = self._artifact_path(board_id, reading_id, filename)
        if not result.is_file():
            raise InputError("This artifact is missing from the local library.")
        return result
