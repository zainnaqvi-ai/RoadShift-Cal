# Technical interview practice

**Draft for the researcher to rewrite.**

Use these as prompts for explaining the files and numbers in your own words.

### 1. Why choose YOLOv8n?

**Draft for the researcher to rewrite.**

A small pretrained detector fits the single-laptop budget. The two-epoch benchmark tested that choice on the actual GPU before the full Japanese run.

### 2. What did the detector learn?

**Draft for the researcher to rewrite.**

Fine-tuning updated network weights to predict damage classes and box locations from Japanese annotations. The learned weights can be evaluated through held-out predictions. Assigning a human-readable rule to an individual weight would require more evidence.

### 3. What did logistic regression learn here?

**Draft for the researcher to rewrite.**

It fitted a slope and an intercept relating the log-odds of a raw score to the probability that a retained detection is a TP. The target comes from matching with an annotated object. The Japanese fit used 670 detections and returned a slope of 0.92079 and an intercept of 0.43708.

### 4. Why use Platt scaling?

**Draft for the researcher to rewrite.**

It gives a simple probability correction that is practical to fit on a small calibration partition. It also gives an inspectable equation. The original and corrected scores can be compared on identical boxes.

### 5. Can high detection performance coexist with poor calibration?

**Draft for the researcher to rewrite.**

Yes. A detector could rank its best boxes first while assigning 90% confidence to boxes that match only half the time. AP measures ranked retrieval. Reliability measures the relationship between predicted probability and observed match frequency.

### 6. Why separate validation and calibration?

**Draft for the researcher to rewrite.**

Validation already affects which detector checkpoint and operating cutoff are chosen. The separate Japanese calibration set provides new outcomes for fitting the confidence correction. Validation selected a raw cutoff of 0.04 before the confidence model was fitted. The two test sets then evaluate that fixed procedure.

### 7. What is IoU, and how does a duplicate count?

**Draft for the researcher to rewrite.**

IoU is the shared area divided by the union of two boxes. Predictions are considered from highest raw score to lowest. A box needs the right class and IoU of at least 0.5 with an unclaimed target. A second box on the same target can count as an FP.

### 8. How was leakage checked?

**Draft for the researcher to rewrite.**

The data pipeline compared image hashes, thumbnail similarity, local visual features and plausible neighboring frames. Connected groups were assigned together. No inferred group crossed partitions. Visually different frames from the same drive can still escape these checks.

### 9. Why Japan and India?

**Draft for the researcher to rewrite.**

RDD2022 provides annotated images with the same four target classes for both. Using Japan for learning and India for held-out evaluation makes one specific transfer question feasible. This design cannot isolate which image or collection differences cause a result.

### 10. What does distribution shift mean here?

**Draft for the researcher to rewrite.**

The target images can have a different mix of road appearances and annotated damage. For example, only two Indian test images contain D10. A per-class performance estimate based on those two examples deserves very little weight.

### 11. What is the Brier score?

**Draft for the researcher to rewrite.**

It averages the squared distance between each probability and its TP/FP label. A confident false alarm receives a large penalty. It applies to the retained boxes, so I would read it alongside recall and missed-object counts.

### 12. How does ECE work?

**Draft for the researcher to rewrite.**

The primary calculation divides [0,1] into ten equal-width bins. For each nonempty bin, it takes the absolute difference between mean score and the fraction matched. The weighted mean of those gaps is ECE. The five-bin version checks sensitivity to grouping.

### 13. Why a paired group bootstrap?

**Draft for the researcher to rewrite.**

Nearby frames can share visual content, and several detections can come from one image. Each resample draws whole inferred groups and uses the same draws for both scoring methods. Its interval reflects test-sample variation conditional on the fitted models.

### 14. Can Platt scaling recover a missed pothole?

**Draft for the researcher to rewrite.**

No. There is no detection to rescore. The protocol also keeps membership fixed using the raw cutoff, so the corrected probabilities cannot change the TP, FP or FN counts in this comparison.

### 15. How would you reproduce a reported number?

**Draft for the researcher to rewrite.**

I would first verify the protocol-v1 tag and manifests. To check an evaluation number, I would use the saved prediction databases and the original annotations, follow the frozen matching rule, and run the evaluation and tests. A full training reproduction belongs in a separate fresh checkout with the pinned environment and pretrained weight digest.
