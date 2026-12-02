# RoadShift-Cal

**Does confidence calibration fitted on Japanese road-damage imagery remain reliable when a YOLOv8n detector encounters Indian road imagery?**

This undergraduate research pilot uses four RDD2022 road-damage classes and one source-to-target comparison. The detector learns on Japan. A separate logistic regression learns how raw detector confidence relates to correct, uniquely matched detections on Japan. Evaluating that same correction on India measures its transfer. A missed object contributes to recall and has no emitted score for calibration.

## Local visual demo

From the project root, open PowerShell and run these commands in the existing Python 3.13 CUDA environment:

```powershell
Set-Location E:\Roadshift-cal
.\.venv\Scripts\python -m pip install -r requirements-demo.txt
.\.venv\Scripts\python -m streamlit run demo/app.py
```

Open [RoadShift-Cal on this computer](http://127.0.0.1:8501). In PyCharm, open the repository and select the shared **RoadShift-Cal Demo** run configuration. It uses `.venv\Scripts\python.exe`, module `streamlit`, parameters `run demo/app.py`, and the project root as its working directory. The demo requires CUDA device 0 and the verified trained checkpoint at `models/roadshift-best.pt`, which is excluded from Git. A fresh environment needs the CUDA packages described below.

Upload a JPG or PNG up to 4000 pixels per side. The app corrects orientation, processes the image in memory, and displays the original beside the numbered predictions. Each table row gives the damage class, raw YOLO confidence and fitted Platt confidence for the same box. Uploads and predictions are never written to research outputs or collected as evidence.

The shared detector reads inference settings from the frozen root `config.yaml`, and the shared calibration function reads its log-odds clipping constant there. Japan validation selected the raw cutoff **0.04** after that configuration was frozen. The demo reads it from `demo/config.yaml` and verifies agreement with `results/threshold.json` and `models/platt.json` before inference. It checks the recorded artifact hashes, class order and inference settings. A mismatch stops detection.

This is an illustrative demo. The model may miss or misclassify damage, and its Japanese calibration may transfer poorly to other imagery. Indian test recall was 2.9%. An empty result cannot establish that a road is undamaged. The model has not been validated for road-safety assessment.

The server binds to the loopback address. Before any public distribution or hosting, review the Ultralytics terms, including license notices, corresponding source for covered distributions and the source offer for remote interaction with modified versions. [Project licensing notes](LICENSES.md) · [Ultralytics licensing](https://www.ultralytics.com/license)

## Held-out results

The Japanese confidence correction showed **no established benefit on the Indian test set**. Both primary point estimates improved in Japan and worsened in India. All four paired 95% intervals included zero. The five-bin sensitivity check favored Platt in Japan. Its Indian interval included zero.

| Test domain | Images | GT boxes | mAP@0.5 | Precision | Recall | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---|
| Japan | 200 | 337 | 0.0951 | 0.1364 | 0.2611 | 88 / 557 / 249 |
| India | 450 | 412 | 0.0113 | 0.0678 | 0.0291 | 12 / 165 / 400 |

The locked raw cutoff was 0.04. Original and corrected probabilities scored the same 645 Japanese and 177 Indian detections. The fitted equation was `sigmoid(0.920790 × logit(p_clipped) + 0.437082)`, learned on 670 Japanese calibration detections. The table reports Platt minus raw intervals from 1,000 paired group draws per domain.

| Metric | Japan, raw → Platt | Japan 95% CI for change | India, raw → Platt | India 95% CI for change |
|---|---:|---:|---:|---:|
| Brier | 0.1164 → 0.1145 | [−0.0053, +0.0008] | 0.0678 → 0.0747 | [−0.0007, +0.0132] |
| ECE, 10 bins | 0.0564 → 0.0264 | [−0.0487, +0.0003] | 0.0428 → 0.0672 | [−0.0406, +0.0584] |
| ECE, 5 bins | 0.0543 → 0.0121 | [−0.0560, −0.0063] | 0.0134 → 0.0672 | [−0.0226, +0.0586] |
| TP/FP AUROC | 0.6606 → 0.6606 | [0, 0] | 0.5798 → 0.5798 | [0, 0] |

Indian D10 has **two boxes in two images from two groups**. Its per-class numbers support description only. Intervals condition on one detector and calibrator and treat inferred visual groups as resampling units. The [numerical guide](STUDY_NOTES/RESULTS_EXPLAINED.md) gives the full Indian class-support and performance table.

## Environment and data on Windows

Open this directory in PyCharm and select `.venv\Scripts\python.exe` as the project interpreter. In PowerShell, start at the repository root. For a new checkout, use a 64-bit Python 3.13 executable to create the environment. The commands below assume that interpreter is available as `py -3.13`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r results/phase1/requirements-lock.txt
.\.venv\Scripts\python src/acquire.py Japan
.\.venv\Scripts\python src/acquire.py India
.\.venv\Scripts\python src/acquire.py inventory
.\.venv\Scripts\python src/prepare_data.py
.\.venv\Scripts\python -m pytest -q tests/test_prepare.py tests/test_research.py
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fLsS -o models/yolov8n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
curl.exe -fLsS -o models/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
.\.venv\Scripts\python src/environment.py
```

The acquisition script fetches stored members from the official Figshare ZIP. It checks member size, outer-member CRC32 and all inner ZIP CRCs, and records SHA-256 for each country archive. The published whole-archive MD5 applies to the complete six-country download. Data preparation opens only the two countries' annotated training directories. The numeric names are candidate sequence hints. The audit records the image evidence used to group them. Exact and similarity matches are checked across the eligible pool before selecting partitions. Ultralytics uses YOLO11n for its built-in mixed-precision self-test. YOLOv8n is the only detector trained.

## Reproduce the research

The original run used seed 2027, YOLOv8n, GPU 0, AMP, AdamW, batch 4 and 416-pixel inputs. It completed eight epochs in 524 seconds and selected epoch 8. The frozen protocol and manifests are in tag `protocol-v1` at `bed79f8`. The analysis implementation was committed at `096c2e9` before final-test inference.

**Checking the existing evidence.** With the demo dependencies installed, run `.\.venv\Scripts\python -m pytest -q` from the repository root. The suite checks the local detector checkpoint, prepared images, original XML and in-memory demo predictions on CUDA device 0. To run only the original 35 research checks, use `.\.venv\Scripts\python -m pytest -q tests/test_prepare.py tests/test_research.py tests/test_saved_results.py`.

**Replaying the cached evaluation.** In a fresh PowerShell session, the block below copies the cached inputs into a new verification directory and writes regenerated metrics, operating-point CSVs and figures there. This uses the original XML archives under `data/raw/` and the fitted coefficients. The cached replay runs on CPU and works without the detector checkpoint.

```powershell
$replay = Join-Path (Get-Location) ('.local/replay-' + [guid]::NewGuid().ToString('N'))
$inputs = @('models/platt.json','results/threshold.json','results/training/training.json','results/training/run/results.csv')
$inputs += Get-ChildItem results/predictions/*.sqlite | ForEach-Object { 'results/predictions/' + $_.Name }
foreach ($inputFile in $inputs) {
    $dest = Join-Path $replay $inputFile
    New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
    Copy-Item -LiteralPath $inputFile -Destination $dest
}
$env:ROADSHIFT_OUTPUT_DIR = $replay
.\.venv\Scripts\python -m src.evaluate
if ($LASTEXITCODE -ne 0) { throw 'Cached evaluation failed' }
.\.venv\Scripts\python -m src.figures
Get-FileHash results/metrics.json, (Join-Path $replay 'results/metrics.json')
```

**Reproducing the whole run independently.** In a new PowerShell session, set a separate output directory. Use the prepared data and verified pretrained weights from the setup above. These commands train once in the new location, lock the validation threshold, fit Platt on Japan calibration and evaluate both test domains. Each prediction cache verifies the checkpoint and manifest before resuming. The primary training entry point refuses to overwrite a completed or partial run.

```powershell
$env:ROADSHIFT_OUTPUT_DIR = Join-Path (Get-Location) '.local/research-reproduction'
.\.venv\Scripts\python -m src.train
.\.venv\Scripts\python -m src.predict japan_validation
.\.venv\Scripts\python -m src.calibrate threshold
.\.venv\Scripts\python -m src.predict japan_calibration
.\.venv\Scripts\python -m src.calibrate fit
.\.venv\Scripts\python -m src.predict japan_test india_test
.\.venv\Scripts\python -m src.evaluate
.\.venv\Scripts\python -m src.figures
.\.venv\Scripts\python -m pytest -q
```

To rebuild the PDF in the replay or reproduction directory, run `python report/build_report.py` in that session with ReportLab 4.4.9 and Pillow available. The report builder honors the same output-directory variable. The original experiment uses the repository root by default.

**Inspecting the artifacts.** Each SQLite file under `results/predictions/` contains a metadata table with the inference settings and provenance. The predictions table contains image ID, domain, group ID and a JSON array of original-pixel boxes in saved order. Each box stores x1, y1, x2, y2, raw confidence and class index. Empty arrays preserve images with no emitted boxes. Compressed CSV files contain the raw-threshold population, match outcomes and both probabilities. The fitted model is portable JSON containing its slope, intercept, clipping constant, optimizer settings, fit counts and provenance.

See the [protocol](PROTOCOL.md), [progress log](PROGRESS.md), [dataset manifests](data/manifests/), [training evidence](results/training/), [machine-readable metrics and bin counts](results/metrics.json), [figures](results/figures/), [research report](report/research_report.pdf) and [study notes](STUDY_NOTES/). This pilot studies one fitted detector, one calibrator and two held-out country samples.

## Licensing and authorship

See [LICENSES.md](LICENSES.md) for the RDD2022 notices, attribution and Ultralytics terms. Raw images, annotations and model checkpoints are excluded from Git.

Codex was used to help implement the code, tests, data-processing and analysis pipelines, and project documentation. The researcher is responsible for reviewing the methodology, independently verifying the experimental evidence, and interpreting the results. The scientific Discussion and Limitations are reserved for the researcher.
