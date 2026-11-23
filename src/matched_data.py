"""Join cached predictions to manifest images and original VOC annotations."""
from contextlib import closing
import json
import sqlite3
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.experiment import CLASSES, ROOT, manifest
from src.metrics import match
from src.predict import database, provenance


def targets(xml, row):
    doc = ElementTree.fromstring(xml)
    w, h = int(row["width"]), int(row["height"])
    truth = []
    for obj in doc.findall("object"):
        cls = obj.findtext("name").strip()
        if cls in CLASSES:
            a, b, c, d = (float(obj.findtext("bndbox/"+key)) for key in ("xmin", "ymin", "xmax", "ymax"))
            truth.append([max(0, a-1), max(0, b-1), min(c, w), min(d, h), CLASSES.index(cls)])
    return np.array(truth, dtype=float).reshape(-1, 5)


def population(split):
    rows = manifest(split)
    path = database(split)
    records, counts = [], []
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db, ZipFile(
            ROOT / f"data/raw/{rows[0]['country']}.zip") as archive:
        if json.loads(db.execute("SELECT json FROM metadata").fetchone()[0]) != provenance(split):
            raise ValueError("Invalid prediction provenance")
        if db.execute("SELECT count(*) FROM predictions").fetchone()[0] != len(rows):
            raise ValueError("Incomplete prediction cache")
        for row in rows:
            entry = db.execute("SELECT domain, group_id, boxes FROM predictions WHERE image_id=?",
                               (row["id"],)).fetchone()
            if entry is None or entry[:2] != (row["country"], row["group"]):
                raise ValueError("Prediction/manifest mismatch")
            boxes = np.asarray(json.loads(entry[2]), dtype=float).reshape(-1, 6)
            truth = targets(archive.read(row["xml"]), row)
            matches = match(boxes, truth)
            counts.append([row["id"], row["group"], *np.bincount(truth[:, 4].astype(int), minlength=4)])
            for i, (_, _, _, _, conf, cls) in enumerate(boxes):
                records.append((row["id"], row["group"], i, int(cls), conf, int(matches[i]), int(matches[i]>=0)))
    pred = pd.DataFrame(records, columns=["id", "group", "index", "cls", "raw", "matched_target", "tp"])
    pred["split"] = split
    truth_counts = pd.DataFrame(counts, columns=["id", "group", *CLASSES])
    return pred, truth_counts
