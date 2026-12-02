# RoadShift-Cal | Interview preparation

## Can a detector's confidence travel?

A road inspector sees a box around a possible crack and a score beside it. Those are two claims. The box says where to look. Reading the score as a probability makes a stronger claim about how often boxes like this one are correct. RoadShift-Cal asks whether a correction learned from Japanese photographs still gives reliable probabilities on Indian photographs.

### Why this question makes a research pilot

RDD2022 supplies labeled photographs from both countries with four shared damage classes. Japan served as the source for learning. India provided a target domain where both the images and the mix of damage could differ. This direction makes one transfer question feasible on a laptop. The design gives no reason to treat either country as representative of roads worldwide.

The demo draws boxes. The experiment makes a comparison: it freezes the detector, defines what counts as a correct box, and compares two scores for the very same predictions. A useful result can be a failure to establish that the correction travels.

### Where each image belongs

| Images | Partition | What its labels can influence |
|---|---|---|
| 700 | Japan training | Update the detector's weights. |
| 120 | Japan validation | Select the checkpoint, stopping point and raw score cutoff. |
| 200 | Japan calibration | Fit one probability correction on retained boxes. |
| 200 | Japan test | Measure performance on new source-domain images. |
| 450 | India test | Evaluate transfer after all choices are locked. |

### Two kinds of learning

**Supervised learning** uses examples with known targets. A training photograph can have zero, one or several labeled rectangles. Each gives a location and a damage class. **Classification** could answer “Does this picture contain a pothole?” **Object detection** must also locate each instance, including a second pothole in the same photograph.

**Transfer learning** starts from weights learned on an earlier task. Fine-tuning adapts those weights to Japanese damage labels. **Generalization** asks how the fitted system behaves on unseen images. The Japanese test probes fresh source images. The Indian test additionally probes distribution shift, a change in the mix or appearance of examples or in what a score predicts.

> **What the pilot established.** The detector found 88 of 337 labeled objects in Japan and 12 of 412 in India. The score correction moved both primary error measures down in Japan and up in India. All four paired intervals included zero. A benefit on Indian imagery remains unestablished.

---

## How the detector learned

**Inside YOLOv8n.** A neural network is a sequence of calculations with adjustable numbers called weights. The nano model's backbone slides learned filters across pixels to extract patterns. The network combines fine spatial detail with coarser scene information. Its detection head reads features at three scales and predicts class scores and box locations. This helps it represent damage of different apparent sizes.

**One update.** Four training images form a mini-batch. The loss measures class and box errors against their labels. Backpropagation computes gradients, which say how a small weight change would affect that loss. AdamW uses these gradients and weight decay to update the weights. An epoch is one pass through the training set. A validation pass measures performance without updating weights.

### Why these training choices?

| Choice | Reason and strength of evidence |
|---|---|
| Nano model, pretrained | A small network and reusable visual features make a short run practical. Larger models and training from scratch were untested alternatives. |
| 416 pixels, batch 4 | More pixels can preserve thin cracks but cost memory and compute. A two-epoch trial on 96 training and 24 validation images confirmed feasibility on the laptop GPU. It did not measure which resolution was best. |
| Eight epochs, patience 3 | A fixed compute cap limited the run. Three epochs without improving validation fitness could stop it early. All eight ran, taking 524 seconds. Epoch 8 had the best validation fitness, the trainer's checkpoint-selection score. |
| One seed, 2027 | Fixing the random starting choices makes this run easier to repeat. One seed leaves variation across training runs unmeasured. Mixed precision used lower-precision arithmetic for parts of training. |

![Training and validation losses and Japanese validation AP across eight epochs](../results/figures/training-curves.png)

*Figure 1. Read the bottom-right panel as Japanese validation performance. The dotted line marks the selected checkpoint. These curves cannot tell us whether additional epochs would improve Indian recall. Distribution focal loss helps the detector learn box boundaries.*

---

## From a box to a probability

### Three thresholds with different jobs

| Value | Compared quantities | Operation |
|---|---|---|
| 0.001 | Detector score against the inference floor | Keep candidate detections for ranking. Images use 416-pixel square padding, standard 32-bit inference, and up to 300 boxes. |
| 0.70 | Overlap of two predictions of the same class | Non-maximum suppression (NMS) removes substantially overlapping lower-scored duplicates. |
| 0.50 | Overlap of prediction and annotation | Score predictions highest raw confidence first. Claim the best unused same-class annotation meeting this IoU. Each annotation can be claimed once. |

**Intersection over union (IoU)** = shared area / area covered by either box. For illustration, 60 shared pixels out of a union of 100 gives IoU 0.60. A correct-class box can claim that target. A later duplicate with no other valid match becomes a false positive.

**A fourth number is the operating cutoff.** Validation tried raw cutoffs 0.01 through 0.99 in 0.01 steps and maximized pooled F1, choosing the higher cutoff on ties. It selected **0.04**. Both the calibration fit and the test comparison keep boxes at or above that raw value. Choosing it on India would use the answers to set the exam.

### What Platt scaling actually fits

The binary label **y** is 1 for a uniquely matched box and 0 for a false alarm. Probability calibration asks whether, among boxes assigned similar scores, the fraction with y = 1 agrees with their mean score. Logistic regression can learn this relationship from one input per box, without changing where the detector looks.

> **Score equation.** Let p be raw confidence. Clip p to [0.000001, 0.999999] to obtain c. Compute x = ln(c / (1 − c)), then z = a × x + b and q = 1 / (1 + exp(−z)). Here ln is the natural logarithm, exp is its inverse, x is log-odds, a is the slope, b is the intercept and q is the calibrated probability. The final transformation is the sigmoid.

Odds compare success with failure. A hypothetical p of 0.8 gives odds of 4 to 1. Clipping keeps the logarithm finite. On the separate Japanese calibration set, logistic regression learned **a = 0.920790** and **b = 0.437082** from **670 boxes (93 TP, 577 FP)**. It minimizes binary log loss with an L2 penalty that discourages extreme slopes. The fixed inverse penalty strength was C = 1.

The positive slope preserves score order here. At p = 0.50 the log-odds are zero, so q is about 0.61. That is a worked example of the fitted function. It gives no guarantee that an individual box is correct. A missing pothole produces no box to rescore.

---

## What the detector found

**True positive (TP)** means a retained box matched a labeled object. **False positive (FP)** means it did not match. **False negative (FN)** means a labeled object had no retained match. These are object and box counts. An image can contain several of each.

| Test sample | Images | Labeled objects | Retained boxes | TP | FP | FN |
|---|---|---|---|---|---|---|
| Japan | 200 | 337 | 645 | 88 | 557 | 249 |
| India | 450 | 412 | 177 | 12 | 165 | 400 |

| Detection measure | Japan | India | What the denominator means |
|---|---|---|---|
| Precision = TP / (TP + FP) | 0.1364 | 0.0678 | Among retained boxes, how many matched? |
| Recall = TP / (TP + FN) | 0.2611 | 0.0291 | Among labeled objects, how many were found? |
| mAP@0.5 | 0.0951 | 0.0113 | Mean ranked average precision over four classes. |

**Work one row aloud.** In India, 12 / 177 = 6.78% precision, while 12 / 412 = 2.91% recall. The numerator stays the same. Switching the denominator switches from false alarms to missed damage. F1 = 2TP / (2TP + FP + FN) combines the two measures at one cutoff.

**How average precision works.** For each class, rank all boxes down to the 0.001 floor and trace precision as recall increases. At each of 101 recall levels, use the highest precision achievable at that recall or higher. An unreachable level contributes zero. Average these values for AP, then average AP over the four represented classes for mAP. The 0.5 in mAP@0.5 refers to matching IoU.

### Indian class support and performance

| Class | Positive images | Positive groups | Boxes | AP@0.5 | Precision | Recall |
|---|---|---|---|---|---|---|
| D00 · Longitudinal crack | 56 | 52 | 83 | 0.0097 | 0.0645 | 0.0241 |
| D10 · Transverse crack | 2 | 2 | 2 | 0.0000 | 0.0000 | 0.0000 |
| D20 · Alligator crack | 116 | 95 | 137 | 0.0341 | 0.1379 | 0.0584 |
| D40 · Pothole | 94 | 77 | 190 | 0.0015 | 0.0235 | 0.0105 |

**Observed:** Indian detection was weak, with 400 misses. D10 had only two boxes in two groups. Its zero recall describes those two misses and gives insufficient support for a credible class-wide conclusion.

**Plausible explanation:** a different mix of damage or image appearances could change which objects the detector recognizes. **Untested hypothesis:** smaller apparent cracks on Indian images account for part of the recall gap. Testing this would need object-size measurements and independent evaluation. Country alone cannot identify the cause.

---

## Did the confidence correction transfer?

| Domain | Measure | Raw | Platt | Change | Paired 95% interval |
|---|---|---|---|---|---|
| Japan | Brier | 0.1164 | 0.1145 | −0.0019 | [−0.0053, +0.0008] |
| Japan | ECE, 10 bins | 0.0564 | 0.0264 | −0.0301 | [−0.0487, +0.0003] |
| Japan | ECE, 5 bins | 0.0543 | 0.0121 | −0.0423 | [−0.0560, −0.0063] |
| Japan | TP/FP AUROC | 0.6606 | 0.6606 | 0.0000 | [0, 0] |
| India | Brier | 0.0678 | 0.0747 | +0.0069 | [−0.0007, +0.0132] |
| India | ECE, 10 bins | 0.0428 | 0.0672 | +0.0244 | [−0.0406, +0.0584] |
| India | ECE, 5 bins | 0.0134 | 0.0672 | +0.0538 | [−0.0226, +0.0586] |
| India | TP/FP AUROC | 0.5798 | 0.5798 | 0.0000 | [0, 0] |

**Brier** = mean of (s − y)² across retained boxes, where s is the probability being evaluated and y is the match label. A hypothetical false alarm scored 0.8 contributes 0.64. **Expected calibration error (ECE)** = sum over nonempty bins of (n / N) × |m − f|. Here n is bin count, N is total retained boxes, m is mean score and f is fraction matched in the bin. Each method bins its own scores. Lower is better for both measures.

![Ten-bin reliability diagrams and bin counts for Japan and India](../results/figures/reliability-10.png)

*Figure 2. Below the diagonal, confidence exceeds the observed match rate. Bars count boxes. In Japan's lowest raw bin, 515 boxes averaged 5.9% confidence and 11.1% matched. Sparse bins deserve less weight.*

**Uncertainty.** Within each country, draw as many whole groups as in the original sample (194 Japan, 381 India). Sampling with replacement allows a group to appear repeatedly. Include groups with no detections. Score both methods on each identical draw. The 2.5th and 97.5th percentiles of 1,000 valid Platt-minus-raw differences give each interval. All four primary intervals include zero. Only the secondary Japanese five-bin ECE interval is entirely favorable. AUROC (area under the receiver operating characteristic curve) measures ranking and stayed fixed. These intervals exclude variation from retraining or refitting.

---

## Interview practice | Defend the design

### 01. What exactly did your model learn?
**Draft for the researcher to rewrite.** Fine-tuning adjusted weights to predict damage classes and box locations. A second model learned how a raw score relates to a correct match among retained Japanese detections.

**Interviewer tests:** two learning targets. **Avoid:** saying the network learned whether a whole road is safe.

### 02. Why these two countries?
**Draft for the researcher to rewrite.** RDD2022 provides comparable labels in both. Learning in Japan and holding India out tests one concrete transfer direction. It leaves country, collection conditions and class mix intertwined.

**Interviewer tests:** choice of target domain. **Avoid:** assuming Indian roads are intrinsically harder.

### 03. Why start with pretrained YOLOv8n?
**Draft for the researcher to rewrite.** Pretraining supplies reusable visual features. The nano architecture kept a 700-image fine-tune feasible on the laptop. The benchmark checked resource feasibility. No larger-model or scratch baseline was run.

**Interviewer tests:** practical choice versus empirical comparison. **Avoid:** claiming nano won a model comparison.

### 04. What do the 416-pixel input, batch of four and eight epochs buy?
**Draft for the researcher to rewrite.** Resolution controls detail and memory. Batch size controls how many images contribute to an update. The cap controls time. The run finished all eight epochs and selected the eighth on Japanese validation fitness.

**Interviewer tests:** training budget. **Avoid:** claiming convergence from a best checkpoint at the cap.

### 05. How did you avoid data leakage?
**Draft for the researcher to rewrite.** Near-identical frames in different partitions could leak a scene. Preparation checked hashes, thumbnails and local visual features, linked similar frames, withheld mixed-country groups and assigned whole groups together. A revisit can escape those checks.

**Interviewer tests:** independence of examples. **Avoid:** promising that inferred groups recover every real drive.

### 06. Why separate validation, calibration and test?
**Draft for the researcher to rewrite.** Validation chose the checkpoint and cutoff. Fresh Japanese labels then fitted the correction. Both test sets measured the fixed procedure. Fitting on Indian test matches would change the question and bias its answer.

**Interviewer tests:** information flow. **Avoid:** using “validation” for every held-out image.

### 07. How would you recognize overfitting or underfitting?
**Draft for the researcher to rewrite.** Overfitting means training improves while unseen performance suffers. Underfitting means the model fails to capture useful patterns even in training. I would compare learning curves and errors across splits. Low Indian recall alone diagnoses neither.

**Interviewer tests:** interpreting learning curves. **Avoid:** treating a country gap as proof of overfitting.

---

## Interview practice | Explain the scores

### 08. How do you decide whether a prediction is correct?
**Draft for the researcher to rewrite.** Process boxes by decreasing raw score. A prediction needs the correct class and IoU of at least 0.50 with an unused annotation. If two boxes identify one crack, only one can claim it.

**Interviewer tests:** one-to-one matching. **Avoid:** counting two hits on one labeled crack.

### 09. Why is the operating threshold so low?
**Draft for the researcher to rewrite.** Of the candidate cutoffs, 0.04 maximized pooled validation F1 under the frozen rule. It is an operating choice tied to these data. A raw score of 0.04 need not imply a 4% chance of a match.

**Interviewer tests:** threshold selection versus calibration. **Avoid:** confusing the cutoff with the 0.001 inference floor.

### 10. Why can a model be confident but wrong?
**Draft for the researcher to rewrite.** A seam might resemble a crack and get a high class score. A correctly named box can also miss the annotation spatially. Whether a score is reliable depends on match frequencies across similar scores.

**Interviewer tests:** class evidence, localization and calibration. **Avoid:** treating one wrong prediction as proof of miscalibration.

### 11. Why can logistic regression calibrate a neural network?
**Draft for the researcher to rewrite.** It uses the neural network's score as a predictor and the observed match as a binary target. A slope and intercept adjust the log-odds. The two-parameter fit is economical, though its shape may be too simple for some domains.

**Interviewer tests:** post-training probability estimation. **Avoid:** saying logistic regression relearns visual features.

### 12. Why do AUROC and AP stay unchanged here?
**Draft for the researcher to rewrite.** AUROC is the chance a random TP outranks a random FP, with half credit for ties. The fitted slope was positive and ranks stayed fixed. Protocol AP uses the original ranked boxes. Probability values can change while ordering stays fixed.

**Interviewer tests:** ranking versus probability quality. **Avoid:** confusing either quantity with accuracy at a single cutoff.

### 13. Can calibration recover the 400 missed Indian objects?
**Draft for the researcher to rewrite.** The comparison locks box membership by raw score before rescoring. Each missed object lacks a retained matching box. Rescoring those already present cannot create a box or change a match.

**Interviewer tests:** the population being scored. **Avoid:** counting FN as zero-confidence examples in Brier.

### 14. Why use both Brier and ECE?
**Draft for the researcher to rewrite.** Brier penalizes squared probability error per box. ECE asks whether averages agree inside confidence ranges. Binning can mask opposing errors. Reading both with recall shows which probability question was answered and how much damage was missed.

**Interviewer tests:** complementary metrics. **Avoid:** judging a detector by its Brier score alone.

---

## Interview practice | Challenge the conclusion

### 15. Why does the detector perform poorly on Indian roads?
**Draft for the researcher to rewrite.** We know the measured gap: recall fell from 26.1% to 2.9%. A shift in damage mix, camera views or visible crack size could contribute. Those factors were not isolated. I would propose an object-size and viewpoint audit on fresh data.

**Interviewer tests:** observation versus cause. **Avoid:** presenting camera differences as a measured explanation.

### 16. Does a 95% interval prove your hypothesis?
**Draft for the researcher to rewrite.** A confidence interval describes uncertainty under a sampling procedure. All primary change intervals contained zero, so the direction is unresolved here. The data remain compatible with some benefit and some harm.

**Interviewer tests:** inference under uncertainty. **Avoid:** assigning a 95% probability to the hypothesis or declaring zero effect.

### 17. Why resample whole groups and pair the methods?
**Draft for the researcher to rewrite.** Boxes in one frame and nearby views can share errors. Whole-group draws preserve that dependence. Scoring raw and Platt on the same draw keeps their difference paired. This estimates test-group variability for the fixed fitted models.

**Interviewer tests:** resampling unit and pairing. **Avoid:** drawing boxes independently or dropping empty groups.

### 18. Why mention D10 and the five-bin result?
**Draft for the researcher to rewrite.** Two Indian D10 boxes give too little support for a reliable per-class judgment. Japan's five-bin ECE interval favored Platt, but that was a secondary sensitivity check. The prespecified ten-bin result remained inconclusive.

**Interviewer tests:** support and selective reporting. **Avoid:** replacing the primary metric with the favorable one.

### 19. What would you improve with more time?
**Draft for the researcher to rewrite.** I would first test whether poor recall persists across seeds and independent drives. I would also collect more transverse-crack examples. Testing local recalibration would require a separate Indian fitting set and a fresh untouched test set.

**Interviewer tests:** designing a fair follow-up. **Avoid:** tuning on the existing Indian test and presenting it as fresh evidence.

### 20. How much of the project was implemented using Codex?
**Draft for the researcher to rewrite.** Codex assisted with code, tests, data processing, analysis, figures and documentation. The project records no percentage of authorship. I would describe my own decisions and contributions individually and identify the work I can defend.

**Interviewer tests:** research ownership. **Avoid:** inventing an authorship percentage or claiming sole implementation.

### 21. How did you personally verify and understand the code?
**Draft for the researcher to rewrite.** I would distinguish the repository's verification record from checks I personally performed. One check I can demonstrate is 12 / (12 + 400) for Indian recall. Before the interview I would trace one saved match and state exactly which checks I completed.

**Interviewer tests:** firsthand understanding. **Avoid:** claiming you wrote the tests or independently replayed the pipeline unless you did.

---

## Rehearse the explanation

### About 20 seconds
**Draft for the researcher to rewrite.** RoadShift-Cal asks whether confidence learned on Japanese road photos travels to India. The same boxes received two scores. The correction lowered both primary errors in Japan and raised them in India, but all four intervals included zero. The pilot could not establish a transfer benefit.

### About one minute
**Draft for the researcher to rewrite.** Imagine a detector marks a crack. There are two questions: did it find the damage, and can we trust the number beside the box? RoadShift-Cal separates them. One small detector learned from 700 Japanese photographs. A different Japanese set taught a two-parameter model how often a predicted box matched an annotation. Then both scores were evaluated on exactly the same boxes in each country. The Indian result shows why the distinction matters. Only 12 of 412 annotated objects were recovered. A probability correction can change the number on those boxes, but it cannot locate the other 400 objects. The primary error estimates improved in Japan and worsened in India. Grouped uncertainty intervals included zero in both countries, so the evidence for transfer is inconclusive.

### About two minutes
**Draft for the researcher to rewrite.** Suppose a detector gives a box a score of 0.7. To read that as a probability, we would like roughly seven out of ten comparable boxes to match real damage. The study asks whether a correction learned in one country continues to work in a second country.

The dataset labels three kinds of crack and potholes. Related road views were grouped before splitting so that very similar frames would stay together. A pretrained YOLOv8n learned from 700 Japanese images. Another 120 Japanese images helped choose the checkpoint and the raw score cutoff. A prediction counted as correct if it had the right class and covered enough of an unclaimed labeled object. On a separate Japanese calibration set, 93 of 670 retained boxes matched. Logistic regression learned a slope and intercept that turned each raw score into a new probability.

Then the choices were locked. The detector found 88 of 337 annotated objects on the Japanese test set and 12 of 412 on the Indian test set. The score comparison kept exactly the same boxes. Brier measured per-box probability error. Ten-bin ECE compared mean confidence with match frequency within each score band. Both went down in Japan and up in India. We resampled whole scene groups, giving both scoring methods the same draw each time. All four primary intervals included zero. The most defensible conclusion is that a Japanese correction gave no established benefit on these Indian images. Explaining the cause of the detection gap would take another study.

### What is the most important thing you learned?
**Draft for the researcher to rewrite.** A confidence metric has a denominator I need to name. India's raw Brier score was lower than Japan's, yet Indian recall was only 2.9%. Both facts can hold because Brier scores the boxes the detector emitted. Recall also counts the damage it missed.

---

## One-page quick revision

### Reconstruct the design from memory

| Prompt | Recall cue |
|---|---|
| What is the question? | Can a Japanese confidence correction transfer to Indian detections? |
| Who learned from what? | Japan 700 train → detector. Japan 120 validation → checkpoint and cutoff. Japan 200 calibration → Platt. Japan 200 and India 450 test → final evaluation. |
| Which settings matter? | YOLOv8n pretrained, 416 pixels, batch 4, seed 2027, AdamW, eight epochs, patience 3. Epoch 8 selected. |
| Which threshold is which? | 0.001 score floor for AP. 0.70 overlap for suppressing duplicate predictions. 0.50 IoU for matching labels. 0.04 raw score for the operating population. |
| What learned the correction? | 670 Japanese boxes: 93 matched, 577 false alarms. Clip at 0.000001 from either end. Slope 0.920790, intercept 0.437082. |

### Reconstruct the finding from counts

| At the raw cutoff | Japan | India |
|---|---|---|
| True / false positives / misses | 88 / 557 / 249 | 12 / 165 / 400 |
| Precision / recall | 13.64% / 26.11% | 6.78% / 2.91% |
| mAP@0.5, using the floor | 0.0951 | 0.0113 |
| Brier, raw → Platt | 0.1164 → 0.1145 | 0.0678 → 0.0747 |
| Ten-bin ECE, raw → Platt | 0.0564 → 0.0264 | 0.0428 → 0.0672 |

**Interpretation in one breath.** Both primary point estimates favored Platt in Japan and worsened in India. All four paired 95% intervals included zero. Japanese five-bin ECE favored Platt in the secondary check. Indian D10 had two boxes in two groups. One seed and inferred scene groups limit what uncertainty was measured.

### Three checks you can demonstrate

**Count:** divide 12 by 177 for Indian precision and by 412 for recall. **Read a plot:** explain the diagonal and use the bar count before trusting a point. **Trace a score:** start with a retained raw box, identify its match label, then follow clipping, log-odds and sigmoid. Name which of these you have personally checked.

> **A real box to trace.** In the saved Indian operating table, prediction 0 for India_000493 is class 2 (D20). Its raw 0.0890 passed the 0.04 cutoff and it matched target 0. Its Platt score was 0.1539. Both scores refer to one true positive. One matched box alone tells you nothing about the match rate among other boxes scored near 0.15.

**Evidence to open.** The frozen design is in `PROTOCOL.md` and `config.yaml`. Trace a box through `src/predict.py`, `src/matched_data.py` and `src/metrics.py`. Inspect the fit in `models/platt.json`, the comparison in `src/evaluate.py` and the full values in `results/metrics.json`. The original figures are in `results/figures/` and the measured summary is in `report/research_report.pdf`.
