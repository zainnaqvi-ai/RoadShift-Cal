"""Cache post-NMS raw detections in SQLite. One transaction per manifest image."""
import argparse
from contextlib import closing
import json
import sqlite3

from src.experiment import (BEST, CFG, CLASSES, FROZEN, MANIFESTS, RESULTS, image_path,
                            load_json, local_yolo, manifest, sha, verify_freeze)

SPLITS = ("japan_validation", "japan_calibration", "japan_test", "india_test")
INFERENCE = {**CFG["inference"], "rect": False, "batch": 1, "half": False, "device": 0}
THRESHOLD = RESULTS / "threshold.json"
PLATT = BEST.parent / "platt.json"


def load_detector(checkpoint):
    model = local_yolo()(checkpoint)
    if list(model.names.values()) != CLASSES:
        raise ValueError("Checkpoint class map mismatch")
    return model


def predict_boxes(model, source, expected_shape):
    """Return post-NMS rows in detector order and original-image coordinates."""
    result = model.predict(source, verbose=False, save=False, **INFERENCE)[0]
    if tuple(result.orig_shape) != expected_shape:
        raise ValueError("Image dimensions disagree with the input")
    return result.boxes.data.cpu().tolist()


def database(split):
    if split not in SPLITS:
        raise ValueError(f"Unknown inference split {split}")
    return RESULTS / "predictions" / (split + ".sqlite")


def provenance(split):
    training = load_json(RESULTS / "training/training.json")
    if not training["completed"]:
        raise ValueError("Incomplete training")
    return dict(split=split, protocol=FROZEN, manifest_sha256=sha(MANIFESTS / f"{split}.csv"),
                checkpoint_sha256=training["best_sha256"], classes=CLASSES, settings=INFERENCE,
                box_fields=["x1", "y1", "x2", "y2", "raw_confidence", "class_index"],
                coordinates="original image pixels; prediction index is array order")


def run(split):
    verify_freeze()
    meta = provenance(split)
    if sha(BEST) != meta["checkpoint_sha256"]:
        raise ValueError("Checkpoint digest mismatch")
    if split != "japan_validation" and load_json(THRESHOLD)["source"] != provenance("japan_validation"):
        raise ValueError("Validation threshold provenance mismatch")
    if split.endswith("_test"):
        fit = load_json(PLATT)
        if fit["source"] != provenance("japan_calibration") or fit["threshold_sha256"] != sha(THRESHOLD):
            raise ValueError("Calibration provenance mismatch")
    rows = manifest(split)
    path = database(split)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY CHECK(id=1), json TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS predictions (image_id TEXT PRIMARY KEY, domain TEXT, group_id TEXT, boxes TEXT)")
        db.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (json.dumps(meta),))
        db.commit()
        if json.loads(db.execute("SELECT json FROM metadata").fetchone()[0]) != meta:
            raise ValueError("Cached predictions belong to a different experiment")
        done = {r[0] for r in db.execute("SELECT image_id FROM predictions")}
        if done - {r["id"] for r in rows}:
            raise ValueError("Unexpected image in cached predictions")
        model = None
        for row in rows:
            if row["id"] in done:
                continue
            if model is None:
                model = load_detector(BEST)
            image = image_path(row)
            if sha(image) != row["sha256"]:
                raise ValueError(f"Image digest mismatch: {image}")
            boxes = predict_boxes(model, str(image), (int(row["height"]), int(row["width"])))
            db.execute("INSERT INTO predictions VALUES(?,?,?,?)",
                       (row["id"], row["country"], row["group"], json.dumps(boxes, allow_nan=False)))
            db.commit()
    print(f"{split}: {len(rows)} cached images ({len(done)} reused)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=SPLITS)
    for partition in parser.parse_args().splits:
        run(partition)
