"""In-memory photo handling and inference for the local demonstration."""
from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont, ImageOps
import yaml

from src.calibrate import rescore
from src.experiment import CFG, CLASSES, FROZEN, ROOT, load_json, sha
from src.predict import INFERENCE, load_detector, predict_boxes


LABELS = {"D00": "Longitudinal crack", "D10": "Transverse crack",
          "D20": "Alligator crack", "D40": "Pothole"}
MAX_SIDE = 4000


class UploadError(ValueError):
    """A problem the user can resolve by choosing a different photo."""


def read_photo(data):
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise UploadError("Choose a JPG or PNG photograph.")
            if max(source.size) > MAX_SIDE:
                raise UploadError("Choose an image no wider or taller than 4000 pixels.")
            source.verify()
        with Image.open(BytesIO(data)) as source:
            return ImageOps.exif_transpose(source).convert("RGB")
    except UploadError:
        raise
    except Image.DecompressionBombError as exc:
        raise UploadError("Choose an image no wider or taller than 4000 pixels.") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise UploadError("The file could not be read. Choose an intact JPG or PNG photograph.") from exc


def load_artifacts():
    hashes = load_json(ROOT / "results/verification/analysis-replay.json")["sha256"]
    for filename in ("models/roadshift-best.pt", "models/platt.json", "results/threshold.json"):
        if sha(ROOT / filename) != hashes[filename]:
            raise ValueError(f"Saved research artifact failed verification: {filename}")
    fit = load_json(ROOT / "models/platt.json")
    selection = load_json(ROOT / "results/threshold.json")
    cutoff = yaml.safe_load((ROOT / "demo/config.yaml").read_text())["operating_threshold"]
    if cutoff != selection["value"] or cutoff != fit["threshold"]:
        raise ValueError("Demo threshold disagrees with validation or calibration.")
    if fit["settings"] != CFG["calibration"] or fit["threshold_sha256"] != hashes["results/threshold.json"]:
        raise ValueError("Calibration settings or threshold provenance disagree.")
    for artifact, split in ((selection, "japan_validation"), (fit, "japan_calibration")):
        source = artifact["source"]
        if (source["split"] != split or source["protocol"] != FROZEN
                or source["classes"] != CLASSES or source["settings"] != INFERENCE
                or source["checkpoint_sha256"] != hashes["models/roadshift-best.pt"]):
            raise ValueError(f"Demo settings disagree with the {split} artifact.")
    return load_detector(ROOT / "models/roadshift-best.pt"), fit


@dataclass(frozen=True)
class Detection:
    class_id: int
    box: tuple[float, float, float, float]
    raw: float
    calibrated: float

    @property
    def label(self):
        code = CLASSES[self.class_id]
        return f"{code} — {LABELS[code]}"


def detect(photo, detector, fit):
    rows = predict_boxes(detector, photo, (photo.height, photo.width))
    retained = [row for row in rows if row[4] >= fit["threshold"]]
    scores = rescore([row[4] for row in retained], fit)
    return [Detection(int(row[5]), tuple(row[:4]), row[4], float(score))
            for row, score in zip(retained, scores, strict=True)]


def annotate(photo, detections):
    result = photo.copy()
    draw = ImageDraw.Draw(result)
    line = max(2, round(max(photo.size) / 360))
    font = ImageFont.load_default(size=max(13, line * 6))
    for index, detection in enumerate(detections, 1):
        x1, y1, x2, y2 = detection.box
        draw.rectangle((x1, y1, x2, y2), outline="#23D5BC", width=line)
        label = f"{index}  {CLASSES[detection.class_id]}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        width, height = right - left + 8, bottom - top + 6
        x = max(0, min(x1, photo.width - width))
        y = max(0, min(y1 - height, photo.height - height))
        draw.rectangle((x, y, x + width, y + height), fill="#143B38")
        draw.text((x + 4 - left, y + 3 - top), label, font=font, fill="white")
    return result
