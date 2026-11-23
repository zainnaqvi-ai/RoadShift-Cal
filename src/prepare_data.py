"""Audit official annotated pools, group visually related frames, create manifests."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
CLASSES = CFG["classes"]
MANIFESTS = ROOT / "data/manifests"
EVIDENCE = ROOT / "results/phase1"


def yolo_box(coords, width, height):
    """Inclusive VOC pixels to continuous normalized YOLO xywh."""
    x1, y1, x2, y2 = coords
    if not np.isfinite(coords).all() or x1 > x2 or y1 > y2:
        raise ValueError("invalid_box")
    left, top = max(0, x1 - 1), max(0, y1 - 1)
    right, bottom = min(width, x2), min(height, y2)
    if right <= left or bottom <= top:
        raise ValueError("invalid_box")
    return ((left + right) / (2 * width), (top + bottom) / (2 * height),
            (right - left) / width, (bottom - top) / height)


def parse_annotation(xml, width, height, stats):
    doc = ET.fromstring(xml)
    if (int(doc.findtext("size/width")), int(doc.findtext("size/height"))) != (width, height):
        raise ValueError("xml_size_mismatch")
    labels = []
    for obj in doc.findall("object"):
        name = obj.findtext("name", "").strip()
        if name not in CLASSES:
            stats["other_label_" + name] += 1
            continue
        coords = [float(obj.findtext("bndbox/" + key)) for key in ("xmin", "ymin", "xmax", "ymax")]
        box = yolo_box(coords, width, height)
        if coords[0] < 1 or coords[1] < 1 or coords[2] > width or coords[3] > height:
            stats["bounded_target_boxes"] += 1
        labels.append((CLASSES.index(name), *box))
    return labels


def signature(gray):
    thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    coeffs = cv2.dct(thumb.astype(np.float32))[:8, :8].flatten()
    coeffs[0] = 0
    bits = np.packbits(coeffs > np.median(coeffs[1:]))
    return int.from_bytes(bits.tobytes(), "big"), thumb.astype(np.int16)


def local_features(gray, orb):
    # Exclude the bottom fifth, where vehicle hoods often remain unchanged.
    view = cv2.resize(gray[:max(1, 4*gray.shape[0]//5)], (240, 160), interpolation=cv2.INTER_AREA)
    keypoints, descriptors = orb.detectAndCompute(view, None)
    return np.array([p.pt for p in keypoints], dtype=np.float32), descriptors


def consistent_scene(a, b, matcher):
    xy_a, desc_a = a
    xy_b, desc_b = b
    if desc_a is None or desc_b is None or min(len(desc_a), len(desc_b)) < 15:
        return False
    pairs = matcher.knnMatch(desc_a, desc_b, k=2)
    good = [m for m, n in pairs if m.distance < 0.74*n.distance]
    if len(good) < 15:
        return False
    x = np.float32([xy_a[m.queryIdx] for m in good])
    y = np.float32([xy_b[m.trainIdx] for m in good])
    transform, inliers = cv2.estimateAffinePartial2D(x, y, method=cv2.RANSAC, ransacReprojThreshold=3)
    if transform is None:
        return False
    keep = inliers.ravel().astype(bool)
    if keep.sum() < 15 or keep.mean() < .65:
        return False
    span = np.ptp(x[keep], axis=0)
    return (span[0] >= 60 and span[1] >= 28 and .72 <= np.linalg.norm(transform[:, 0]) <= 1.4
            and np.max(np.abs(transform[:, 2])) <= 55)


def read_country(country, pool_stats):
    rows = []
    stats = pool_stats[country]
    orb = cv2.ORB_create(nfeatures=200, nlevels=4, edgeThreshold=12, fastThreshold=12)
    with ZipFile(ROOT / f"data/raw/{country}.zip") as archive:
        entries = [name for name in archive.namelist() if name.startswith(f"{country}/train/")]
        xml = {Path(n).stem: n for n in entries if n.lower().endswith(".xml")}
        images = sorted(n for n in entries if n.lower().endswith(".jpg"))
        if len(xml) != sum(n.lower().endswith(".xml") for n in entries):
            raise ValueError("Ambiguous XML stem")
        if len(images) != len({Path(n).stem for n in images}):
            raise ValueError("Ambiguous image stem")
        stats.update({"official_train_images": len(images), "xml_files": len(xml),
                      "orphan_xml": len(set(xml) - {Path(n).stem for n in images})})
        for path in images:
            stem = Path(path).stem
            if stem not in xml:
                stats["missing_xml"] += 1
                continue
            payload = archive.read(path)
            with Image.open(io.BytesIO(payload)) as image:
                width, height = image.size
                exif = image.getexif()
                if exif.get(274, 1) != 1:
                    stats["nonstandard_orientation"] += 1
                    continue
                stats["gps_tag_present"] += int(bool(exif.get(34853)))
                stats["datetime_tag_present"] += int(bool(exif.get(306)))
                gray = np.asarray(image.convert("L"))
            try:
                labels = parse_annotation(archive.read(xml[stem]), width, height, stats)
            except ValueError as exc:
                stats[str(exc)] += 1
                continue
            phash, thumb = signature(gray)
            rows.append(dict(id=stem, country=country, member=path, xml=xml[stem],
                             width=width, height=height, sha256=hashlib.sha256(payload).hexdigest(),
                             phash=phash, thumb=thumb, features=local_features(gray, orb), labels=labels))
        stats["eligible"] = len(rows)
    return rows


def group_frames(rows):
    cv2.setRNGSeed(CFG["seed"])
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    parents = list(range(len(rows)))
    links = []
    hashes = np.array([r["phash"] for r in rows], dtype=np.uint64)
    seen_digest = {}
    seen_number = {}
    neighbor_phash = []

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def link(i, j, reason, hd):
        a, b = root(i), root(j)
        parents[max(a, b)] = min(a, b)
        links.append(dict(image_a=rows[j]["id"], image_b=rows[i]["id"], reason=reason, hamming=hd))

    for i, row in enumerate(rows):
        digest = row["sha256"]
        if digest in seen_digest:
            link(i, seen_digest[digest], "same_bytes", 0)
        seen_digest[digest] = i
        distances = np.bitwise_count(hashes[:i] ^ hashes[i])
        for j in np.flatnonzero(distances <= 14):
            j = int(j)
            diff = np.abs(row["thumb"] - rows[j]["thumb"]).mean()
            if distances[j] <= 10 and diff <= 16:
                link(i, j, "global_visual", int(distances[j]))
            elif diff <= 27 and consistent_scene(row["features"], rows[j]["features"], matcher):
                link(i, j, "global_geometry", int(distances[j]))
        match = re.fullmatch(r"(.+)_(\d+)", row["id"])
        if not match:
            continue
        prefix, number = match[1], int(match[2])
        for gap in (1, 2, 3):
            j = seen_number.get((prefix, number - gap))
            if j is None:
                continue
            hd = int(distances[j])
            if gap == 1:
                neighbor_phash.append(hd)
            # Top two thirds contain more scene context than repeated dashboard pixels.
            diff = np.abs(row["thumb"][:21] - rows[j]["thumb"][:21]).mean()
            if hd <= 22 and diff <= 30:
                link(i, j, "neighbor_visual", hd)
            elif consistent_scene(row["features"], rows[j]["features"], matcher):
                link(i, j, "neighbor_geometry", hd)
        seen_number[prefix, number] = i
    for i, row in enumerate(rows):
        row["group"] = rows[root(i)]["id"]
    return links, neighbor_phash


def assign(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
        row["split"] = "unused"
    rng = random.Random(CFG["seed"])
    for country, targets in CFG["targets"].items():
        ids = sorted(k for k, group in groups.items() if {r["country"] for r in group} == {country})
        rng.shuffle(ids)
        for split, target in targets.items():
            count = 0
            while ids and count < target:
                group = groups[ids.pop()]
                for row in group:
                    row["split"] = f"{country.lower()}_{split}"
                count += len(group)
    return groups


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def support(rows):
    counts = [Counter(box[0] for box in r["labels"]) for r in rows]
    details = {}
    for k, name in enumerate(CLASSES):
        n = sum(c[k] > 0 for c in counts)
        b = sum(c[k] for c in counts)
        g = len({r["group"] for r, c in zip(rows, counts) if c[k]})
        details[name] = dict(images=n, boxes=b, groups=g, percent=round(100*n/len(rows), 2),
                             low_support=g < 10 or b < 20)
    return dict(images=len(rows), groups=len({r["group"] for r in rows}), boxes=sum(c.total() for c in counts),
                multiclass_images=sum(len(c) > 1 for c in counts), empty_images=sum(not c for c in counts),
                classes=details, absent=[k for k, v in details.items() if not v["images"]])


def materialize(rows):
    for country in CFG["targets"]:
        with ZipFile(ROOT / f"data/raw/{country}.zip") as z:
            for row in rows:
                split = row["split"]
                if row["country"] != country or split == "unused":
                    continue
                folder = ROOT / "data/prepared"
                dest = folder / "images" / split / (row["id"] + ".jpg")
                label = folder / "labels" / split / (row["id"] + ".txt")
                dest.parent.mkdir(parents=True, exist_ok=True)
                label.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(row["member"]))
                label.write_text("".join(f"{k} " + " ".join(f"{v:.9f}" for v in box) + "\n"
                                         for k, *box in row["labels"]), encoding="ascii")


def main():
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(Counter)
    rows = sorted([r for c in CFG["targets"] for r in read_country(c, stats)], key=lambda r: r["id"])
    links, neighbor_hd = group_frames(rows)
    groups = assign(rows)
    splits = defaultdict(list)
    for row in rows:
        if row["split"] != "unused":
            splits[row["split"]].append(row)
    for key in ("group", "sha256", "id"):
        ownership = defaultdict(set)
        for name, partition in splits.items():
            for row in partition:
                ownership[row[key]].add(name)
        if any(len(v) > 1 for v in ownership.values()):
            raise ValueError(f"{key} crosses partitions")
    fields = ["id", "country", "split", "group", "member", "xml", "width", "height", "sha256"]
    write_csv(MANIFESTS / "pool.csv", rows, fields)
    write_csv(MANIFESTS / "links.csv", links, ["image_a", "image_b", "reason", "hamming"])
    for name, partition in splits.items():
        write_csv(MANIFESTS / f"{name}.csv", partition, fields)
    materialize(rows)
    evidence = dict(pool=stats, eligible=len(rows), groups=len(groups),
                    largest_group=max(map(len, groups.values())),
                    multiple_image_groups=sum(len(g)>1 for g in groups.values()),
                    mixed_country_groups=sum(len({r["country"] for r in g})>1 for g in groups.values()),
                    links_by_reason=Counter(l["reason"] for l in links),
                    duplicate_bytes_extra_images=len(rows)-len({r["sha256"] for r in rows}),
                    consecutive_pairs=len(neighbor_hd),
                    median_consecutive_phash=float(np.median(neighbor_hd)) if neighbor_hd else None,
                    group_split_overlap=0, image_id_split_overlap=0, byte_hash_split_overlap=0,
                    splits={s: support(p) for s, p in splits.items()})
    (EVIDENCE / "audit.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
