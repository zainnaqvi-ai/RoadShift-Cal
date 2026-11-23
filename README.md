# RoadShift-Cal

**Does confidence calibration fitted on Japanese road-damage imagery remain reliable when a YOLOv8n detector encounters Indian road imagery?**

This undergraduate research pilot uses four RDD2022 road-damage classes and one source-to-target comparison. The detector learns on Japan. A separate logistic regression will learn how raw detector confidence relates to correct, uniquely matched detections on Japan. Evaluating that same correction on India measures its transfer. A missed object contributes to recall and has no emitted score for calibration.

## Phase 1 reproduction on Windows

Open this directory in PyCharm and select `.venv\Scripts\python.exe` as the project interpreter. In PowerShell, start at the repository root. For a new checkout, use a 64-bit Python 3.13 executable to create the environment. The commands below assume that interpreter is available as `py -3.13`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r results/phase1/requirements-lock.txt
.\.venv\Scripts\python src/acquire.py Japan
.\.venv\Scripts\python src/acquire.py India
.\.venv\Scripts\python src/acquire.py inventory
.\.venv\Scripts\python src/prepare_data.py
.\.venv\Scripts\python -m pytest -q
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fLsS -o models/yolov8n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
curl.exe -fLsS -o models/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
.\.venv\Scripts\python src/environment.py
.\.venv\Scripts\python src/benchmark.py --reproduce
```

The acquisition script fetches stored members from the official Figshare ZIP. It checks member size, outer-member CRC32 and all inner ZIP CRCs, and records SHA-256 for each country archive. The published whole-archive MD5 applies to the complete six-country download. Data preparation opens only the two countries' annotated training directories. The numeric names are candidate sequence hints. The audit records the image evidence used to group them. Exact and similarity matches are checked across the eligible pool before selecting partitions. Ultralytics uses YOLO11n for its built-in mixed-precision self-test. YOLOv8n is the only detector trained.

## Evidence

Phase 1 is complete. The five partitions contain 700/120/200/200 Japanese images (training/validation/calibration/test) and 450 Indian test images. India has two D10 boxes in two images. All 14 preparation checks passed, and a second preparation reproduced all seven manifests byte-for-byte. The local tag `protocol-v1` identifies the pre-evaluation freeze at `bed79f8`.

The GPU benchmark took 52.50 seconds, including setup and final validation. Epochs took 16.45 and 12.42 seconds including validation. Peak PyTorch allocation was 292.49 MiB. The recommendation awaiting researcher approval is one run capped at eight epochs. Detection and calibration research outcomes remain unmeasured. The reproduction command writes to `.local/benchmark-reproduction` and preserves the original evidence.

The [execution log](PROGRESS.md) contains the complete class distributions and hardware measurements. The [protocol](PROTOCOL.md) specifies the threshold, calibration population and statistical uncertainty. The [manifests](data/manifests/) identify the original archive members. All measurements can be inspected in the [Phase 1 evidence directory](results/phase1/).

## Licensing and authorship

See [LICENSES.md](LICENSES.md) for the RDD2022 notices, attribution and Ultralytics terms. Raw images, annotations and model checkpoints are excluded from Git.

Codex was used to help implement the code, tests, data-processing and analysis pipelines, and project documentation. The researcher is responsible for reviewing the methodology, independently verifying the experimental evidence, and interpreting the results. The scientific Discussion and Limitations are reserved for the researcher.
