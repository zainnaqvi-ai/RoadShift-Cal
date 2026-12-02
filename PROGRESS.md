# Phase 1 execution log

- Created the local repository and a project-specific CPython 3.13.14 environment. The default interpreter is 3.14.4.
- NVIDIA reports an RTX 3000 Ada Generation Laptop GPU with 8,188 MiB, compute capability 8.9 and driver 596.71. The driver advertises CUDA compatibility through 13.2.
- The project repository's Japan S3 link returned HTTP 403. The official Figshare v1 record is accessible. Its metadata and published archive checksum are saved in `results/phase1/figshare.json`.
- Read the ZIP64 central directory of Figshare file 38030910. The Japan and India entries are individually stored and have separate archive CRC32 values. Downloaded the authors' label map and file inventory. Their MD5 hashes match Figshare metadata. The official map uses IDs 1–4 in D00/D10/D20/D40 order. The YOLO mapping uses IDs 0–3 in that same order.
- Wrote the research protocol and a deterministic preparation pipeline before observing partition class distributions or performing any detector inference. Implemented the two-epoch feasibility entry point with allocation counters and device telemetry.
- India download verified at 526,709,145 bytes. Its 17,371 JPEG/XML filenames match the published file list. The training tree has 7,706 images and 7,706 XMLs. It contains additional historical label codes, which the four-class conversion counts and excludes.
- Japan download verified at 1,072,598,857 bytes. All 23,639 Japanese JPEG/XML filenames match the official inventory. CRC checks pass for both country ZIPs and every enclosed member. The full six-country archive was not downloaded.

## Data and leakage audit

There were 10,506 paired Japanese training images/XMLs and 7,706 Indian pairs. Two Indian images had nonstandard EXIF orientation and were excluded. Nineteen target boxes needed boundary clipping across the two eligible pools. The audit records counts of historical labels outside the four-class task. An image with zero target boxes can contain other annotated objects.

Across 18,210 eligible images the audit found zero repeated JPEG byte hashes and 15,879 inferred groups. Of these, 924 contained multiple images, the largest had 284 images, and none spanned countries. The graph contains 2,085 global thumbnail/hash links, 852 global links confirmed by local feature geometry and 196 visually supported filename-neighbor links. These counts describe edges, which may be redundant within a group. There were 14,404 consecutive-ID pairs and their median perceptual-hash distance was 30 bits out of 64. Image IDs, exact byte hashes and assigned groups had zero cross-partition overlap.

The Japanese files contained no EXIF capture timestamps. The Indian files had no DateTimeOriginal or DateTimeDigitized entries. The 6,016 eligible Indian images with a general modification time carry editor metadata. These dates cannot establish capture order. A visual spot check of six linked pairs found recurring landmarks in widely separated IDs, including Japan_002459/Japan_009424 and India_003822/India_005898. Japan_002038/Japan_002041 show different road views despite their nearby IDs and weak visual link. Conservative groups can include unrelated scenes. Changed viewpoints and revisits can also evade matching. The bootstrap uses inferred groups as the closest available proxy for independent observations.

### Partition support

Each class cell gives **images containing the class / annotated boxes**. One image can appear in multiple columns.

| Partition | Images | Groups | Boxes | D00 | D10 | D20 | D40 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Japan training | 700 | 667 | 1,032 | 189 / 262 | 152 / 255 | 300 / 379 | 70 / 136 |
| Japan validation | 120 | 116 | 171 | 28 / 33 | 23 / 41 | 56 / 75 | 17 / 22 |
| Japan calibration | 200 | 195 | 319 | 52 / 70 | 51 / 88 | 84 / 118 | 29 / 43 |
| Japan test | 200 | 194 | 337 | 61 / 82 | 38 / 73 | 95 / 125 | 30 / 57 |
| India test | 450 | 381 | 412 | 56 / 83 | **2 / 2** | 116 / 137 | 94 / 190 |

### India test audit

Of 450 images, 239 have zero annotated target boxes and 48 contain two or more target classes. All four classes occur.

| Class | Images | Images (%) | Boxes | Positive groups | Low support |
|---|---:|---:|---:|---:|---|
| D00 longitudinal crack | 56 | 12.44 | 83 | 52 | No |
| D10 transverse crack | 2 | 0.44 | 2 | 2 | **Yes** |
| D20 alligator crack | 116 | 25.78 | 137 | 95 | No |
| D40 pothole | 94 | 20.89 | 190 | 77 | No |

Indian D10 support is too low for a credible class-specific comparison. The threshold was declared before sampling. All groups retain their original seeded assignments.

### Preparation tests

The initial fixture run passed seven checks. Six integration checks awaited the manifests. A later full run, including the additional pool-wide edge/ownership check, passed all 14 checks in 17.84 seconds with zero failures or skips. This includes round-trip comparison against original XML and image bytes in all five partitions.
A second end-to-end preparation from the verified archives reproduced every byte of all seven manifests, including the full candidate pool and link graph. SHA-256 values are in `results/phase1/manifest-sha256.txt`.

## Protocol freeze and hardware

The local annotated tag `protocol-v1` resolves to `bed79f82944c0aba8fb12aade6a41d4ae48fe825`, containing the protocol and all seven manifests. It predates the feasibility benchmark and any final-test evaluation.

Windows 11 Pro build 26300 reports an Intel Core i9-13900H (14 cores, 20 threads) and 32 GiB installed RAM. NVIDIA driver 596.71 reports a CUDA ceiling of 13.2. PyTorch 2.9.1+cu128 used runtime 12.8 successfully on GPU 0, an RTX 3000 Ada Generation Laptop GPU with 8,188 MiB VRAM. A CUDA tensor computation produced the expected value. Python is 3.13.14 and Ultralytics is 8.3.225. After restoring the pinned NumPy and Pillow wheels, pip's dependency check found zero broken requirements. The final environment passed all 14 tests in 23.99 seconds, with zero failures or skips. Full versions are in `results/phase1/requirements-lock.txt`.

## Feasibility and approval gate

The only training run used pretrained YOLOv8n, 416-pixel images, batch four, GPU 0 and AMP. The built-in AMP self-test passed. The seeded sample contained 96 Japanese training images (142 target boxes) and 24 Japanese validation images (37 boxes), with all classes present in both. Training and final validation completed without CUDA or training errors. An Ultralytics configuration-directory fallback warning occurred during startup. The benchmark entry point now creates the local settings directory in advance.

| Measurement | Epoch 1 | Epoch 2 |
|---|---:|---:|
| Training only | 15.30 s | 9.58 s |
| Training plus validation and callbacks | 16.45 s | 12.42 s |

The instrumented run took 52.50 s including setup and final validation. Peak PyTorch allocation was 292.49 MiB and peak reservation was 318 MiB. Sampled whole-device usage peaked at 477 MiB and GPU temperature at 41 °C. Device samples are spaced about one second apart and can miss brief peaks. The allocation counter records the maximum across the instrumented run.

Scaling epoch 2 training time by 700/96 and its remaining time by 120/24 gives approximately 84 s per full epoch. This projects to approximately 7–11 minutes for five to eight epochs, plus setup, checkpointing and final validation. The estimate depends on throughput and laptop thermal/power conditions.

**Recommendation awaiting explicit researcher approval:** start from the original pretrained weights, seed 2027, at most eight epochs, Japan validation early-stopping patience three, 416 pixels, batch four, AMP, GPU 0, AdamW with initial learning rate 0.001, zero dataloader workers and no image cache. The benchmark establishes resource feasibility. Its small validation subset provides no final performance or calibration evidence. Full training, calibrator fitting and final-test inference remain pending. There are no outstanding Phase 1 technical blockers.

## Phase 2 — approval and launch

The researcher approved one main run, capped at eight epochs, under protocol-v1. The training entry point verifies the tag, all manifest digests, pretrained weight digest, and every training and validation image and label before fitting.

Before any final-test inference, all 30 preparation and research-method checks passed. They cover matching ties, IoU endpoints, the raw threshold grid, AP, calibration membership and clipping, Brier reference values, ECE endpoints, paired group multiplicity, and invalid-bootstrap handling. The implementation retains one row in the raw cache for every image, including empty detection arrays.

### Completed main training

The single run finished all eight epochs in 524.25 seconds. Epoch 8 had the highest native validation fitness (0.04230) and supplied the saved best checkpoint. Training consumed 700 images and validation consumed 120, with zero corrupt images reported. AMP remained active. Measured peak allocation was 317.44 MiB and peak reservation was 344 MiB. The checkpoint SHA-256 is 086331e6639b65546ca331496a36de1d5165564fe306bfbab5866ba24d1073bd.
GPU telemetry recorded 519 samples, peaking at 45 °C and 503 MiB whole-device memory. During batch-one prediction Ultralytics occasionally logged its NMS wall-time warning. In the pinned implementation, output for the current image is assigned after NMS and before the time check (ultralytics/utils/nms.py lines 157–164). The batch contains one image, so this warning leaves no further batch images pending.

### Phase 3 — prediction cache and validation threshold

All 120 validation images were inferred once. The prescribed grid selected raw confidence 0.04, with 48 TP, 321 FP and 123 FN. All 99 grid rows, the manifest, checkpoint and prediction digest are recorded in results/threshold.json. This threshold was saved before any calibration fit or final-test inference.

### Phase 4 — calibrator locked before final inference

All 200 Japan calibration images have cached outputs. At the locked cutoff, 670 detections from 151 images supplied 93 TP and 577 FP. L2 logistic regression converged in 13 iterations, with slope 0.9207899220 and intercept 0.4370819895. Its JSON record binds the Japanese calibration manifest, predictions, checkpoint and threshold via SHA-256.

The final prediction caches are complete for 200 Japanese and 450 Indian test images. Statistical evaluation reads these saved boxes without running the detector.

### Phase 5 — held-out evaluation

The frozen analysis produced results/metrics.json, two operating-population CSV files, the 5- and 10-bin counts, and the 1,000-draw paired group bootstrap in each country. Both final domains were analyzed with the previously saved threshold and calibrator.

| Country | Operating detections | TP / FP / FN | mAP50 | Precision | Recall |
|---|---:|---|---:|---:|---:|
| Japan | 645 | 88 / 557 / 249 | 0.0951 | 0.1364 | 0.2611 |
| India | 177 | 12 / 165 / 400 | 0.0113 | 0.0678 | 0.0291 |

In Japan the paired Brier difference was −0.00189 (95% CI −0.00532 to +0.00084), and the 10-bin ECE difference was −0.03008 (−0.04867 to +0.00026). In India the differences were +0.00691 (−0.00068 to +0.01322) and +0.02441 (−0.04057 to +0.05836), respectively. Every primary interval included zero. The Japanese five-bin ECE interval excluded zero in the direction of improvement. All 1,000 draws were valid for all reported differences in both domains. Only two Indian images contained D10. Its AP, precision and recall are descriptive only.

### Verification

- Reverified both official country ZIP hashes. The manifest and protocol diff against the freeze tag is empty.
- All 35 tests passed, with zero failures or skips. The artifact checks validate the checkpoint digest, calibration provenance, class support, image membership, unique TP claims, AP, Brier, AUROC and bin counts. An independent calculation using whole-group totals reproduced both countries' Brier, ECE10 and ECE5 interval endpoints to an absolute tolerance of 1e−12.
- Replayed the analysis from all four saved databases. The metrics JSON and both operating-population CSV archives were byte-identical. Checkpoint, calibrator, raw databases and threshold retained their digests. The verification records are under `results/verification/`.

### Phases 6–7 — report and researcher materials

The two-page report and README present the primary results, secondary bin sensitivity, support counts, uncertainty and Codex assistance. The report keeps Discussion and Limitations reserved for the researcher. Four separate study files cover ML concepts, 15 interview questions, three spoken explanations, and a numerical reading guide. Each interview answer and spoken explanation is explicitly marked as a draft to rewrite.

The main run, calibration fit and final evaluation follow protocol-v1. No post-hoc scientific analyses were added. The completed research is ready for researcher review.

### Recovery and final verification — 24 November 2026

The interrupted session had already committed the complete research deliverables at `a3c9350`. Recovery began from a clean working tree. The remaining work was to repeat verification and record the handoff.

- The checkpoint passed its recorded SHA-256 and ZIP integrity checks, loaded on CPU with the four expected classes, and contained finite floating-point tensors. All four SQLite caches passed integrity, manifest-membership and provenance checks (970 image records). Original artifact hashes matched the previous replay record.
- A fresh replay in an isolated directory used the saved coefficients, threshold, predictions and original XML. The full metrics JSON, both operating-population CSV archives and all three scientific PNGs matched the originals byte for byte. A separately rebuilt two-page PDF matched the saved report in extracted text and rendered pixels on both pages. The README and numerical study tables matched at their displayed precision. All 15 interview answers and three spoken explanations carry the draft label.
- A separate calculation explicitly expanded each of the 1,000 sampled group draws into its detection rows, including repeated groups and groups with zero retained detections. It reproduced the paired percentile endpoints for Brier, ECE10, ECE5 and AUROC in both countries. All draws were valid. The largest endpoint difference was below 6 × 10⁻¹⁷. All four primary intervals include zero.
- The complete suite passed again: **35 passed in 24.34 seconds, zero failures or skips**. The protocol, configuration and all split manifests match `protocol-v1` at `bed79f8`. Review against the pre-evaluation implementation found only reliability-plot presentation and an unused import changed in the research source. Validation selected the threshold, and only Japan calibration supplied the Platt fit. Audit groups have zero cross-partition overlap. Their independence remains inferred from visual evidence.
- The original model, fit, caches, metrics, figures and PDF were preserved. Discussion and Limitations remain reserved for the researcher. The README now gives a cached replay command that keeps its outputs separate from the original evidence.

### Local visual demo — 24 November 2026

- Added the approved Streamlit photo uploader, original and annotated views, numbered class labels, confidence table and scientific notice. The UI handles JPEG and PNG decoding, EXIF rotation, RGB conversion, the inclusive 4000-pixel side limit and empty results. Uploaded pixels and detections stay in memory.
- Extracted the existing detector load and post-NMS box-reading calls in `src/predict.py` for both entry points. The demo uses the research Platt scoring function. The root configuration predates threshold selection, so `demo/config.yaml` records the selected raw cutoff of 0.04. Startup of the detector checks it against validation and calibration, verifies the artifact hashes and checks settings against recorded provenance.
- Ran the original validation fixture `Japan_000179.jpg` through CUDA device 0 via both an in-memory upload and the file-based research inference function. Both matched the frozen SQLite record on all five retained rows in order. Class IDs matched exactly. Absolute tolerances were 0.001 original-image pixels and 0.000001 for raw and calibrated probabilities. A separate boundary test checked inclusion at exactly the cutoff.
- Installed Streamlit 1.67.0 under the existing CPython 3.13.14 with the research dependency constraints. `pip check` passed. The complete suite passed **47 tests in 72.81 seconds**, including the 35 original checks. All ten SHA-256 digests in the research replay record matched, and the protocol, root configuration and manifests matched `protocol-v1`.
- Launched the documented command on 127.0.0.1:8501. The health endpoint returned `ok`. A fresh browser uploaded the fixture and displayed five detections and two loaded images. The page also fit a 390-pixel viewport without horizontal page overflow. Checked the shared PyCharm configuration's interpreter path, module, parameters and working directory. Reviewed the installed Ultralytics license, including section 13, and linked the distribution terms in the README. The demo ran locally.

### Interview study guide — 24 November 2026

Created the 10-page interview preparation PDF and editable Markdown source in `STUDY_NOTES/`. The guide includes two original figures, 21 interview questions, four spoken drafts and a final revision sheet. Reopened and rendered the PDF, checked all 25 draft labels and verified the detection tables, calibration scores and paired intervals against the saved research metrics.
