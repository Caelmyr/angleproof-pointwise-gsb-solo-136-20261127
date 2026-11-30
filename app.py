"""AngleProof local workbench server."""

from __future__ import annotations

import json
import os
import threading
import time

from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

from angleproof import archive
from angleproof.bench import Bench, TOOLS, adopt
from angleproof.imaging import InputError, MAX_BYTES, elements
from angleproof.library import Library, Reading

PROJECT = Path(__file__).resolve().parent
META_TYPE = {"PNG": "image/png", "JPEG": "image/jpeg", "TIFF": "image/tiff", "BMP": "image/bmp", "WEBP": "image/webp"}
EXPORT_TYPE = {".png": "image/png", ".pdf": "application/pdf", ".csv": "text/csv"}
PREVIEW_MAX_AGE = 12 * 60
PREVIEW_MAX_BYTES = 84 * 1024 * 1024
PREVIEW_LIMIT = 16


@dataclass(frozen=True, slots=True)
class Preview:
    board_id: str
    reading: Reading
    created_at: float
    bytes: int


class Previews:
    def __init__(self):
        self.lock = threading.Lock()
        self.entries: OrderedDict[str, Preview] = OrderedDict()
        self.usage = 0

    def _discard(self, token: str) -> None:
        self.usage -= self.entries.pop(token).bytes

    def add(self, board_id: str, reading: Reading) -> str:
        amount = sum(len(file) for file in reading.files.values()) + len(archive.print_json(reading.view()))
        if amount > PREVIEW_MAX_BYTES:
            raise InputError("The reading is too large to preview. Use a smaller field.")
        key = uuid4().hex
        with self.lock:
            current = time.monotonic()
            expired = [
                token for token, record in self.entries.items()
                if current - record.created_at > PREVIEW_MAX_AGE
            ]
            for token in expired:
                self._discard(token)
            self.entries[key] = Preview(board_id, reading, current, amount)
            self.usage += amount
            while self.usage > PREVIEW_MAX_BYTES or len(self.entries) > PREVIEW_LIMIT:
                self._discard(next(iter(self.entries)))
        return key

    def get(self, board_id: str, token: str) -> Reading:
        with self.lock:
            cached = self.entries.get(token) if isinstance(token, str) else None
            if cached is None or cached.board_id != board_id:
                raise InputError("Run the tool again to restore its preview.")
            if time.monotonic() - cached.created_at > PREVIEW_MAX_AGE:
                self._discard(token)
                raise InputError("Run the tool again to restore its preview.")
            self.entries.move_to_end(token)
        return cached.reading


def body() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise InputError("Expected a JSON object.")
    return data


def results_info(reading: Reading, token: str) -> dict:
    state = reading.state
    return {"token": token, **reading.view(), "adoptable": any(key in state for key in ("adopt", "place", "source_settings"))}


def create_app(data_dir: Path | None = None) -> Flask:
    app = Flask(__name__, static_folder="web", static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 128_000
    local_path = data_dir or Path(os.environ.get("ANGLEPROOF_DATA", PROJECT / ".angleproof"))
    library = Library(local_path)
    cache = Previews()
    examples_dir = PROJECT / "examples"
    samples = json.loads((examples_dir / "index.json").read_text(encoding="utf-8"))

    @app.errorhandler(InputError)
    def input_error(exc: InputError):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return jsonify(error="The selected image is above the 17 MiB upload limit."), 413

    @app.get("/")
    def home():
        return send_from_directory(PROJECT / "web", "index.html")

    @app.get("/health")
    def health():
        with library.connect() as db:
            db.execute("SELECT 1").fetchone()
        return jsonify(ok=True, product="AngleProof")

    @app.get("/api/catalog")
    def catalog():
        return jsonify({
            "samples": [
                {"id": key, "title": value["title"], "note": value["note"],
                 "thumbnail": f"/examples/{value['thumbnail']}"}
                for key, value in samples.items()
            ],
            "boards": library.boards(),
            "tools": list(TOOLS),
        })

    @app.get("/examples/<filename>")
    def example_asset(filename: str):
        allowed = {sample["thumbnail"] for sample in samples.values()}
        if filename not in allowed:
            return jsonify(error="Sample thumbnail unavailable."), 404
        return send_from_directory(examples_dir, filename)

    @app.post("/api/boards")
    def create_board():
        content = body()
        return jsonify(library.create_board(content.get("name"), content.get("note"))), 201

    @app.post("/api/samples/<sample_name>")
    def create_sample(sample_name: str):
        if sample_name not in samples:
            raise InputError("Choose an available synthetic sample.")
        return jsonify(library.add_sample(sample_name, samples[sample_name], examples_dir)), 201

    @app.get("/api/boards/<board_id>")
    def get_board(board_id: str):
        return jsonify(library.board(board_id))

    @app.patch("/api/boards/<board_id>")
    def edit_board(board_id: str):
        content = body()
        return jsonify(library.change_board(board_id, content.get("name"), content.get("note")))

    @app.post("/api/boards/<board_id>/sources")
    def add_source(board_id: str):
        if "original" not in request.files:
            raise InputError("Choose an image file.")
        upload = request.files["original"]
        selected = library.add_source(
            board_id, upload.stream.read(MAX_BYTES + 1), upload.filename or "original",
            request.form.get("name"), request.form.get("role", "scan"), request.form.get("angle"),
        )
        return jsonify(selected), 201

    @app.patch("/api/boards/<board_id>/sources/<source_id>")
    def edit_source(board_id: str, source_id: str):
        content = body()
        return jsonify(library.update_source(board_id, source_id, content.get("name"), content.get("angle")))

    @app.post("/api/boards/<board_id>/active")
    def activate(board_id: str):
        library.active_source(board_id, body().get("source"))
        return jsonify(library.board(board_id))

    @app.get("/api/boards/<board_id>/originals/<source_id>/pixels.png")
    def get_pixels(board_id: str, source_id: str):
        path, _ = library.source_content(board_id, source_id, oriented=True)
        return send_file(path, mimetype="image/png", max_age=900)

    @app.get("/api/boards/<board_id>/originals/<source_id>/download")
    def get_raw(board_id: str, source_id: str):
        path, info = library.source_content(board_id, source_id, oriented=False)
        return send_file(path, mimetype=META_TYPE[info["image_format"]], as_attachment=True,
                         download_name=info["filename"], max_age=0)

    @app.post("/api/boards/<board_id>/run/<tool>")
    def analyze(board_id: str, tool: str):
        work = Bench(library, board_id, body())
        report = work.run(tool)
        token = cache.add(board_id, report)
        return jsonify(results_info(report, token))

    @app.get("/api/boards/<board_id>/preview/<token>/<filename>")
    def preview(board_id: str, token: str, filename: str):
        value = cache.get(board_id, token)
        item = value.files.get(filename)
        if item is None:
            raise InputError("This file is unavailable in the preview.")
        mimetype = EXPORT_TYPE.get(Path(filename).suffix, "application/octet-stream")
        return send_file(BytesIO(item), mimetype=mimetype, download_name=filename,
                         as_attachment=bool(request.args.get("download")), max_age=0)

    @app.post("/api/boards/<board_id>/adopt")
    def adopt_reading(board_id: str):
        chosen = body()
        record = cache.get(board_id, chosen.get("token"))
        return jsonify(adopt(library, board_id, record.state))

    @app.post("/api/boards/<board_id>/readings")
    def save_reading(board_id: str):
        chosen = body()
        report = cache.get(board_id, chosen.get("token"))
        return jsonify(library.save(board_id, report, chosen.get("name"))), 201

    @app.get("/api/boards/<board_id>/readings/<reading_id>")
    def get_reading(board_id: str, reading_id: str):
        return jsonify(library.reading(board_id, reading_id))

    @app.post("/api/boards/<board_id>/confirm-lightbox")
    def confirm_lightbox(board_id: str):
        chosen = body()
        check_id = chosen.get("check")
        if not isinstance(check_id, str):
            raise InputError("Choose a saved relight check.")
        return jsonify(library.confirm_lightbox(board_id, check_id))

    @app.get("/api/boards/<board_id>/readings/<reading_id>/export/<form>")
    def export_reading(board_id: str, reading_id: str, form: str):
        record = library.reading(board_id, reading_id)
        if form == "json":
            data, extension, mime = archive.print_json(record), "json", "application/json"
        elif form == "csv":
            data, extension, mime = archive.to_csv(record["body"]["rows"]), "csv", "text/csv"
        else:
            raise InputError("Download this reading as JSON or CSV.")
        return send_file(BytesIO(data), mimetype=mime, as_attachment=True,
                         download_name=f"{record['kind']}-{reading_id}.{extension}")

    @app.get("/api/boards/<board_id>/readings/<reading_id>/files/<filename>")
    def saved_artifact(board_id: str, reading_id: str, filename: str):
        path = library.artifact(board_id, reading_id, filename)
        return send_file(path, mimetype=EXPORT_TYPE.get(path.suffix), download_name=filename,
                         as_attachment=bool(request.args.get("download")))

    @app.post("/api/boards/<board_id>/export")
    def export_board(board_id: str):
        content = body()
        name, data = archive.evidence(library, board_id, elements(content.get("readings"), "readings", 1, 12),
                                      content.get("include_originals") is True)
        return send_file(BytesIO(data), mimetype="application/zip", as_attachment=True, download_name=name)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host=os.getenv("BIND_ADDRESS", "127.0.0.1"), port=int(os.getenv("PORT", "19942")),
            threaded=True, debug=False)
