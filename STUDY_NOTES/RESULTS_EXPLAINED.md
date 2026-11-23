# Reading the numerical results

The operating threshold was 0.04 on the original detector score. Each retained box gets a TP or FP label by class-aware one-to-one matching. All probabilities in a country comparison refer to those same boxes.

## Detection

| Domain | Images | Annotated boxes | Floor detections | Retained | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Japan | 200 | 337 | 35534 | 645 | 88 | 557 | 249 |
| India | 450 | 412 | 45449 | 177 | 12 | 165 | 400 |

TP counts matched boxes, FP counts emitted boxes without a match, and FN counts missed annotations. At a fixed denominator, more TP and fewer FP or FN are preferable. Raw counts alone do not adjust for different sample sizes.

| Metric | Japan | India | How to read it | What it cannot establish alone |
|---|---:|---:|---|---|
| mAP@0.5 | 0.0951 | 0.0113 | Higher is better. Average AP across four classes from the ranked boxes down to 0.001. | Whether the numerical scores are trustworthy probabilities. |
| Precision | 0.1364 | 0.0678 | Higher is better. Fraction of retained boxes that match. | How many annotated objects the detector missed. |
| Recall | 0.2611 | 0.0291 | Higher is better. Fraction of annotated objects recovered above threshold. | How many false alarms were emitted. |

These detection metrics use the fixed detector. The frozen protocol specifies intervals for paired confidence-score differences. It does not specify an interval for the cross-country detection gap.

## Confidence on retained detections

| Domain | Metric | Raw | Platt | Platt minus raw | Paired 95% CI | Valid draws |
|---|---|---:|---:|---:|---|---:|
| Japan | BRIER | 0.1164 | 0.1145 | -0.0019 | [-0.0053, 0.0008] | 1000/1000 |
| Japan | ECE10 | 0.0564 | 0.0264 | -0.0301 | [-0.0487, 0.0003] | 1000/1000 |
| Japan | ECE5 | 0.0543 | 0.0121 | -0.0423 | [-0.0560, -0.0063] | 1000/1000 |
| Japan | AUROC | 0.6606 | 0.6606 | 0.0000 | [0.0000, 0.0000] | 1000/1000 |
| India | BRIER | 0.0678 | 0.0747 | 0.0069 | [-0.0007, 0.0132] | 1000/1000 |
| India | ECE10 | 0.0428 | 0.0672 | 0.0244 | [-0.0406, 0.0584] | 1000/1000 |
| India | ECE5 | 0.0134 | 0.0672 | 0.0538 | [-0.0226, 0.0586] | 1000/1000 |
| India | AUROC | 0.5798 | 0.5798 | 0.0000 | [0.0000, 0.0000] | 1000/1000 |

- **Brier** averages squared probability error on each box. Lower is better. It cannot identify which confidence band is overconfident or underconfident.
- **ECE10** averages the absolute gap between confidence and match frequency in ten equal-width bins, weighted by counts. Lower is better. ECE alone hides the direction of the gap and opposing errors within a bin.
- **ECE5** repeats that same calculation with five equal-width bins. Lower is better. Its value describes this binning and cannot establish calibration at every individual score.
- **AUROC** measures the ordering of TP/FP pairs. Higher is better. With strictly increasing rescoring the ordering stays the same, so an unchanged AUROC is compatible with a change in Brier or ECE. AUROC alone cannot measure probability accuracy.

## Reading the intervals

Each interval uses 1,000 paired group draws within its own country. Each draw includes all detections of every sampled group, counted again if the group repeats. The detector and fitted calibrator stay fixed. The interval measures variability under this test-group resampling procedure and excludes model-training variability.

**Japan.** For Brier, the direction is inconclusive under the paired interval. For primary ECE, the direction is inconclusive under the paired interval. For five-bin ECE, the paired interval supports a lower value after calibration.

**India.** For Brier, the direction is inconclusive under the paired interval. For primary ECE, the direction is inconclusive under the paired interval. For five-bin ECE, the direction is inconclusive under the paired interval.

## Indian per-class support

| Class | Positive images | Share | Boxes | Positive groups | AP@0.5 | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| D00 | 56 | 12.44% | 83 | 52 | 0.0097 | 0.0645 | 0.0241 |
| D10 | 2 | 0.44% | 2 | 2 | 0.0000 | 0.0000 | 0.0000 |
| D20 | 116 | 25.78% | 137 | 95 | 0.0341 | 0.1379 | 0.0584 |
| D40 | 94 | 20.89% | 190 | 77 | 0.0015 | 0.0235 | 0.0105 |

The Indian D10 estimates describe two boxes in two images. That support is insufficient for a credible per-class performance comparison. NA means the metric's denominator was zero.

Inspect the [metric file](../results/metrics.json) for full precision and per-bin counts. The [primary reliability diagram](../results/figures/reliability-10.png) shows where observed match frequency sits above or below each method's mean confidence.
