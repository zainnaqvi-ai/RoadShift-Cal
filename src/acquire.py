"""Fetch only two stored country ZIP members of the official Figshare v1 ZIP64."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import zlib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://ndownloader.figshare.com/files/38030910"
# (local header offset, stored member size, CRC32) from the v1 central directory.
MEMBERS = {"India": (609341032, 526709145, 4052154104),
           "Japan": (1136050224, 1072598857, 3778273996)}
CHUNK = 16 * 1024**2


def verify_inventory():
    evidence = {}
    for file_id, dest, md5 in [
        (38030826, "data/raw/official_file_list.txt", "08993a6e2bca4a841c2f37b526e52d96"),
        (38030820, "results/phase1/official_label_map.pbtxt", "1c2f8cabf4217798538989ebe203db2e"),
    ]:
        path = ROOT / dest
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            subprocess.run(["curl.exe", "-fsSL", "--retry", "3", "-o", str(path),
                            f"https://ndownloader.figshare.com/files/{file_id}"], check=True)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != md5:
                raise ValueError(f"Official checksum mismatch for {dest}")
        evidence[dest] = md5
    listing = (ROOT / "data/raw/official_file_list.txt").read_text()
    for country in MEMBERS:
        # Basenames are unique within each file type and country in this release.
        expected = sorted(re.findall(rf"\b{country}_\d+\.(?:xml|jpg)\b", listing, re.I))
        with zipfile.ZipFile(ROOT / f"data/raw/{country}.zip") as z:
            found = sorted(Path(p).name for p in z.namelist() if p.lower().endswith((".xml", ".jpg")))
        if not expected or expected != found:
            raise ValueError(f"Official filename inventory differs for {country}")
        evidence[country] = {"matching_image_and_xml_filenames": len(found)}
    (ROOT / "results/phase1/inventory.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(evidence)


def fetch(country):
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    header, size, crc = MEMBERS[country]
    # Stored ZIP member with a 30-byte header, ASCII name and no extra field.
    start = header + 30 + len(f"RDD2022/{country}.zip")
    archive = raw / f"{country}.zip"
    parts = raw / f"{country}-parts"
    parts.mkdir(exist_ok=True)

    def chunk(offset):
        length = min(CHUNK, size - offset)
        path = parts / str(offset)
        if path.exists() and path.stat().st_size == length:
            return path
        tmp = Path(str(path) + ".tmp")
        suffix = Path(str(path) + ".suffix")
        for attempt in range(6):
            received = tmp.stat().st_size if tmp.exists() else 0
            if received == length:
                break
            first = start + offset + received
            end = start + offset + length - 1
            # Each request gets a fresh Figshare redirect to avoid expired S3 signatures.
            suffix.unlink(missing_ok=True)
            cmd = ["curl.exe", "-fsSL", "--connect-timeout", "30", "--speed-time", "90",
                   "--speed-limit", "4096", "--max-filesize", str(end-first+1), "--range",
                   f"{first}-{end}", "-o", str(suffix), f"{URL}?request={first}-{time.time_ns()}"]
            result = subprocess.run(cmd, check=False)
            if suffix.exists() and result.returncode in (0, 18, 28, 56):
                with tmp.open("ab") as out, suffix.open("rb") as src:
                    shutil.copyfileobj(src, out)
            suffix.unlink(missing_ok=True)
            if result.returncode:
                time.sleep(min(2**attempt, 12))
        if not tmp.exists() or tmp.stat().st_size != length:
            raise ValueError(f"Short response for {country} offset {offset}")
        tmp.replace(path)
        return path

    if not archive.exists():
        temp = archive.with_suffix(".assembling")
        with ThreadPoolExecutor(max_workers=4) as pool, temp.open("wb") as out:
            for part in pool.map(chunk, range(0, size, CHUNK)):
                with part.open("rb") as src:
                    shutil.copyfileobj(src, out)
    else:
        temp = archive
    digest = hashlib.sha256()
    found_crc = 0
    with temp.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            digest.update(block)
            found_crc = zlib.crc32(block, found_crc)
    if temp.stat().st_size != size or found_crc != crc:
        raise ValueError(f"{country} member differs from official ZIP directory")
    with zipfile.ZipFile(temp) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"Inner member CRC failed: {bad}")
    if temp != archive:
        temp.replace(archive)
    for offset in range(0, size, CHUNK):
        (parts / str(offset)).unlink(missing_ok=True)
    evidence = {"country": country, "source": URL, "file_id": 38030910,
                "header_offset": header, "bytes": size, "crc32": f"{crc:08x}",
                "sha256": digest.hexdigest(), "all_inner_crcs_verified": True}
    destination = ROOT / "results/phase1"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"archive_{country}.json").write_text(json.dumps(evidence, indent=2))
    print(evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("country", choices=[*MEMBERS, "inventory"])
    country = parser.parse_args().country
    if country == "inventory":
        verify_inventory()
    else:
        fetch(country)
