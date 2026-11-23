from collections import Counter
import csv
import hashlib
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest

from src.prepare_data import CLASSES, assign, group_frames, parse_annotation, support, yolo_box

ROOT = Path(__file__).resolve().parents[1]


def test_full_extent_and_single_pixel():
    assert yolo_box([1, 1, 100, 50], 100, 50) == (0.5, 0.5, 1, 1)
    assert yolo_box([11, 6, 30, 15], 100, 50) == pytest.approx((.2, .2, .2, .2))
    assert yolo_box([1, 1, 1, 1], 100, 50) == (.005, .01, .01, .02)


@pytest.mark.parametrize("box", [[3, 5, 2, 9], [110, 10, 120, 20], [1, 1, float("nan"), 5]])
def test_invalid_box(box):
    with pytest.raises(ValueError):
        yolo_box(box, 100, 50)


def test_four_class_mapping_and_unknowns():
    assert CLASSES == ["D00", "D10", "D20", "D40"]
    xml = "<annotation><size><width>40</width><height>30</height></size>"
    for name in [*CLASSES, "D44"]:
        xml += (f"<object><name>{name}</name><bndbox><xmin>0</xmin><ymin>2</ymin>"
                "<xmax>10</xmax><ymax>20</ymax></bndbox></object>")
    stats = Counter()
    rows = parse_annotation(xml + "</annotation>", 40, 30, stats)
    assert [r[0] for r in rows] == [0, 1, 2, 3]
    assert stats == {"other_label_D44": 1, "bounded_target_boxes": 4}


def test_groups_precede_sampling():
    rows = [dict(id=f"Japan_{i:06d}", sha256=str(i), phash=h,
                 country="Japan", features=([], None), thumb=np.full((32, 32), v, dtype=np.int16))
            for i, h, v in [(1, 0, 50), (2, 65535, 55), (33, 0, 50), (34, 2**64-1, 200)]]
    links, _ = group_frames(rows)
    assert {l["reason"] for l in links} == {"global_visual", "neighbor_visual"}
    groups = assign(rows)
    assert len(groups) == 2
    assert rows[0]["group"] == rows[1]["group"] == rows[2]["group"]
    assert all(len({r["split"] for r in g}) == 1 for g in groups.values())


def test_multiclass_support_counts():
    stats = support([dict(group="a", labels=[(0,), (0,), (1,)]),
                     dict(group="a", labels=[(0,)]), dict(group="b", labels=[])])
    assert stats["classes"]["D00"] == dict(images=2, boxes=3, groups=1, percent=66.67, low_support=True)
    assert stats["multiclass_images"] == stats["empty_images"] == 1
    assert stats["absent"] == ["D20", "D40"]


def test_actual_split_isolation_and_materialization():
    files = sorted((ROOT / "data/manifests").glob("*.csv"))
    if not (ROOT / "data/manifests/pool.csv").is_file():
        pytest.skip("Data preparation has not run")
    partitions = [p for p in files if p.stem.startswith(("japan_", "india_"))]
    assert len(partitions) == 5
    owners = {}
    for path in partitions:
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows
        for r in rows:
            assert r["split"] == path.stem
            for key in ("group", "id", "sha256"):
                assert owners.setdefault((key, r[key]), path.stem) == path.stem
            prepared = ROOT / "data/prepared"
            assert (prepared / "images" / path.stem / (r["id"]+".jpg")).is_file()
            label = prepared / "labels" / path.stem / (r["id"]+".txt")
            for line in label.read_text().splitlines():
                k, x, y, w, h = map(float, line.split())
                assert k in (0, 1, 2, 3) and w > 0 and h > 0
                assert x-w/2 >= -1e-8 and y-h/2 >= -1e-8
                assert x+w/2 <= 1+1e-8 and y+h/2 <= 1+1e-8


def test_recorded_edges_are_internal_to_pool_components():
    folder = ROOT / "data/manifests"
    if not (folder / "pool.csv").is_file():
        pytest.skip("Data preparation has not run")
    with (folder / "pool.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {r["id"]: r for r in rows}
    assert len(by_id) == len(rows)
    owners = {}
    for row in rows:
        for key in ("sha256", "group"):
            assert owners.setdefault((key, row[key]), row["split"]) == row["split"]
    with (folder / "links.csv").open(newline="") as stream:
        for edge in csv.DictReader(stream):
            assert by_id[edge["image_a"]]["group"] == by_id[edge["image_b"]]["group"]


@pytest.mark.parametrize("split", ["japan_train", "japan_validation", "japan_calibration", "japan_test", "india_test"])
def test_roundtrip_against_archive(split):
    manifest = ROOT / f"data/manifests/{split}.csv"
    if not manifest.exists():
        pytest.skip("Data preparation has not run")
    with manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    with ZipFile(ROOT / f"data/raw/{rows[0]['country']}.zip") as archive:
        for r in rows[::max(1, len(rows)//16)]:
            base = ROOT / "data/prepared"
            image = (base / "images" / split / (r["id"] + ".jpg")).read_bytes()
            assert hashlib.sha256(image).hexdigest() == r["sha256"]
            assert image == archive.read(r["member"])
            xml = ET.fromstring(archive.read(r["xml"]))
            objects = [obj for obj in xml.findall("object") if obj.findtext("name").strip() in CLASSES]
            lines = (base / "labels" / split / (r["id"] + ".txt")).read_text().splitlines()
            assert len(lines) == len(objects)
            w, h = int(r["width"]), int(r["height"])
            for line, obj in zip(lines, objects):
                k, x, y, bw, bh = map(float, line.split())
                assert CLASSES[int(k)] == obj.findtext("name").strip()
                recovered = [(x-bw/2)*w+1, (y-bh/2)*h+1, (x+bw/2)*w, (y+bh/2)*h]
                voc = [float(obj.findtext("bndbox/"+key)) for key in ("xmin","ymin","xmax","ymax")]
                assert recovered == pytest.approx(np.clip(voc, 1, [w,h,w,h]), abs=1e-4)
