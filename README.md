# RoadShift-Cal

**Does confidence calibration fitted on Japanese road-damage imagery remain reliable when a YOLOv8n detector encounters Indian road imagery?**

This undergraduate research pilot uses four RDD2022 road-damage classes and one source-to-target comparison. The detector learns on Japan. A separate logistic regression will learn how raw detector confidence relates to correct, uniquely matched detections on Japan. Evaluating that same correction on India measures its transfer. A missed object contributes to recall and has no emitted score for calibration.

## Phase 1 reproduction on Windows

Open this directory in PyCharm and select `.venv\Scripts\python.exe` as the project interpreter. In PowerShell, start at the repository root. For a new checkout, use a 64-bit Python 3.13 executable to create the environment. The commands below assume that interpreter is available as `py -3.13`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python src/acquire.py Japan
.\.venv\Scripts\python src/acquire.py India
.\.venv\Scripts\python src/acquire.py inventory
.\.venv\Scripts\python src/prepare_data.py
.\.venv\Scripts\python -m pytest -q
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fLsS -o models/yolov8n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
curl.exe -fLsS -o models/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
.\.venv\Scripts\python src/environment.py
.\.venv\Scripts\python src/benchmark.py
```

The acquisition script fetches stored members from the official Figshare ZIP. It checks member size, outer-member CRC32 and all inner ZIP CRCs, and records SHA-256 for each country archive. The published whole-archive MD5 applies to the complete six-country download. Data preparation opens only the two countries' annotated training directories. The numeric names are candidate sequence hints. The audit records the image evidence used to group them. Exact and similarity matches are checked across the eligible pool before selecting partitions. Ultralytics uses YOLO11n for its built-in mixed-precision self-test. YOLOv8n is the only detector trained.

## Evidence

Read [PROGRESS.md](PROGRESS.md) for execution status. [PROTOCOL.md](PROTOCOL.md) specifies the threshold rule, calibration fit, detection population, uncertainty and reporting decisions. [Manifests](data/manifests/) identify the source archive members. [Phase 1 evidence](results/phase1/) records hardware, provenance, audit and benchmark measurements as they become available. The benchmark measures feasibility. Research performance metrics require the separately approved main run.

## Licensing and authorship

See [LICENSES.md](LICENSES.md) for the RDD2022 notices, attribution and Ultralytics terms. Raw images, annotations and model checkpoints are excluded from Git.

Codex was used to help implement the code, tests, data-processing and analysis pipelines, and project documentation. The researcher is responsible for reviewing the methodology, independently verifying the experimental evidence, and interpreting the results. The scientific Discussion and Limitations are reserved for the researcher.
