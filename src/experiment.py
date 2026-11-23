"""Shared paths, provenance and integrity checks for the protocol-v1 experiment."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(os.environ.get("ROADSHIFT_OUTPUT_DIR", str(ROOT))).resolve()
RESULTS = OUTPUT / "results"
PREPARED = ROOT / "data/prepared"
MANIFESTS = ROOT / "data/manifests"
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
CLASSES = CFG["classes"]
BEST = OUTPUT / "models/roadshift-best.pt"
FROZEN = "bed79f82944c0aba8fb12aade6a41d4ae48fe825"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_freeze():
    commit = subprocess.check_output(["git", "rev-list", "-1", "protocol-v1"], cwd=ROOT, text=True).strip()
    if commit != FROZEN:
        raise ValueError("Unexpected protocol-v1 commit")
    subprocess.run(["git", "diff", "--exit-code", "protocol-v1", "--", "PROTOCOL.md",
                    "config.yaml", "data/manifests"], cwd=ROOT, check=True)
    for line in (ROOT / "results/phase1/manifest-sha256.txt").read_text().splitlines():
        expected, filename = line.split()
        if sha(MANIFESTS / filename) != expected:
            raise ValueError(f"Manifest digest mismatch: {filename}")


def manifest(split):
    with (MANIFESTS / f"{split}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r["split"] != split or r["country"].lower() != split.split("_")[0] for r in rows):
        raise ValueError(f"Unexpected manifest membership: {split}")
    return rows


def image_path(row):
    return PREPARED / "images" / row["split"] / (row["id"] + ".jpg")


def verify_prepared(rows):
    from collections import Counter
    from src.prepare_data import parse_annotation
    with ZipFile(ROOT / f"data/raw/{rows[0]['country']}.zip") as archive:
        for row in rows:
            if sha(image_path(row)) != row["sha256"]:
                raise ValueError(f"Image has changed: {row['id']}")
            boxes = parse_annotation(archive.read(row["xml"]), int(row["width"]), int(row["height"]), Counter())
            expected = "".join(f"{k} " + " ".join(f"{v:.9f}" for v in coords) + "\n" for k, *coords in boxes)
            labels = PREPARED / "labels" / row["split"] / (row["id"] + ".txt")
            if labels.read_text() != expected:
                raise ValueError(f"Training annotation mismatch: {row['id']}")


def local_yolo():
    for key, folder in (("YOLO_CONFIG_DIR", "ultralytics"), ("MPLCONFIGDIR", "matplotlib")):
        path = ROOT / ".local" / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO, settings
    settings.update({"sync": False, "weights_dir": str(ROOT / "models")})
    return YOLO
