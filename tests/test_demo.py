"""Verify the upload path against the saved experiment and Streamlit's UI."""
from contextlib import closing
from io import BytesIO
import json
import sqlite3

import numpy as np
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from demo import detection
from src.calibrate import rescore
from src.experiment import ROOT, image_path, manifest, sha
from src.predict import predict_boxes


def encoded(image, fmt="PNG", **options):
    buffer = BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def fixture_image():
    row = next(r for r in manifest("japan_validation") if r["id"] == "Japan_000179")
    path = image_path(row)
    assert sha(path) == row["sha256"]
    return path


def test_real_fixture_matches_research_and_frozen_predictions(fixture_image):
    photo = detection.read_photo(fixture_image.read_bytes())
    model, fit = detection.load_artifacts()
    demo = detection.detect(photo, model, fit)
    research = predict_boxes(model, str(fixture_image), (photo.height, photo.width))
    db = ROOT / "results/predictions/japan_validation.sqlite"
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        cached = json.loads(conn.execute("SELECT boxes FROM predictions WHERE image_id=?",
                                         (fixture_image.stem,)).fetchone()[0])
    for rows in (cached, research):
        retained = [row for row in rows if row[4] >= fit["threshold"]]
        assert len(demo) == len(retained) == 5 < len(rows)
        assert [d.class_id for d in demo] == [int(r[5]) for r in retained]
        np.testing.assert_allclose([d.box for d in demo], [r[:4] for r in retained], rtol=0, atol=1e-3)
        raw = [r[4] for r in retained]
        np.testing.assert_allclose([d.raw for d in demo], raw, rtol=0, atol=1e-6)
        np.testing.assert_allclose([d.calibrated for d in demo], rescore(raw, fit), rtol=0, atol=1e-6)


def test_threshold_inclusive_and_applied_before_calibration(monkeypatch):
    fit = json.loads((ROOT / "models/platt.json").read_text())
    threshold = fit["threshold"]
    below = np.nextafter(threshold, 0)
    assert rescore(below, fit) > threshold
    rows = [[0, 0, 1, 1, below, 0], [0, 0, 1, 1, threshold, 1]]
    monkeypatch.setattr(detection, "predict_boxes", lambda *args: rows)
    kept = detection.detect(Image.new("RGB", (2, 2)), None, fit)
    assert [(d.class_id, d.raw) for d in kept] == [(1, threshold)]


@pytest.mark.parametrize("data", [b"wrong", encoded(Image.new("RGB", (8, 8)), "GIF"),
                                  encoded(Image.new("RGB", (8, 8)))[:45],
                                  encoded(Image.new("RGB", (8, 8)), "JPEG")[:-15]])
def test_rejects_invalid_or_unsupported_upload(data):
    with pytest.raises(detection.UploadError):
        detection.read_photo(data)


@pytest.mark.parametrize("size", [(4001, 2), (2, 4001)])
def test_rejects_oversized_image(size):
    with pytest.raises(detection.UploadError, match="4000"):
        detection.read_photo(encoded(Image.new("L", size)))


def test_accepts_exactly_4000_and_converts_to_rgb():
    result = detection.read_photo(encoded(Image.new("L", (4000, 3), 78)))
    assert (result.mode, result.size, result.getpixel((0, 0))) == ("RGB", (4000, 3), (78, 78, 78))


def test_exif_rotation_preserves_orientation():
    image = Image.new("RGB", (32, 16), "red")
    image.paste("blue", (16, 0, 32, 16))
    exif = Image.Exif()
    exif[274] = 6
    photo = detection.read_photo(encoded(image, "JPEG", exif=exif))
    assert photo.size == (16, 32)
    assert photo.getpixel((8, 4))[0] > 245
    assert photo.getpixel((8, 28))[2] > 245
    assert photo.getexif().get(274, 1) == 1


def test_streamlit_upload_and_display(fixture_image):
    app = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=90).run()
    assert app.title[0].value == "RoadShift-Cal"
    notice = app.info[0].value
    widget = app.file_uploader(key="photo")
    widget.upload("damaged.png", b"invalid", "image/png").run()
    assert app.error and app.info[0].value == notice
    app.file_uploader(key="photo").upload(fixture_image.name, fixture_image.read_bytes(), "image/jpeg").run()
    assert not app.exception and not app.error
    table = app.dataframe[0].value
    assert len(table) == 5 and list(table["Box"]) == list(range(1, 6))
    assert table.iloc[0]["Damage class"] == "D40 — Pothole"
    assert table.iloc[0]["Raw YOLO"] == pytest.approx(0.41151, abs=1e-5)
    assert list(table.columns) == ["Box", "Damage class", "Raw YOLO", "Platt-calibrated"]
    assert [image.captions for image in app.get("image")] == [["Original photograph"], ["Predicted damage"]]
    assert app.info[0].value == notice


def test_no_retained_detections_message(monkeypatch):
    monkeypatch.setattr(detection, "load_artifacts", lambda: (None, {"threshold": 0.04}))
    monkeypatch.setattr(detection, "predict_boxes", lambda *args: [])
    app = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
    app.file_uploader(key="photo").upload("road.png", encoded(Image.new("RGB", (80, 40))), "image/png").run()
    assert not app.error and not app.exception and not app.dataframe
    assert app.info[-1].value == "No detections above the operating threshold. The model may still miss damage."
    assert len(app.get("image")) == 2
