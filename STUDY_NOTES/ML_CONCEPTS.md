# How the RoadShift-Cal experiment works

## From labeled images to detections

In supervised learning, examples pair an input with a target. Here the input is a road photograph. Each target gives a damage class and a rectangle around that damage. A single image can contain several rectangles, several classes, or zero target objects. That makes “was the image classified correctly?” an incomplete description of the task.

YOLOv8n is a small object detector. During training, it processes a mini-batch of four images, compares its outputs with the annotations, and uses backpropagation to compute how each weight affects the loss. AdamW uses these gradients to update the weights. Starting with pretrained features gives this small pilot a starting point for recognizing visual patterns. The Japanese training labels tell the model which patterns should produce the four road-damage classes and where to place boxes.

A bounding box has a position and an extent. Intersection over union (IoU) divides the area shared by two boxes by the area covered by either. If their intersection is 60 square pixels and their union is 100, IoU is 0.60. This measures overlap. A box still needs the correct class and an available target. Two predictions on the same crack can produce one true positive (TP) and one false positive (FP). A ground-truth crack without a matching prediction is a false negative (FN).

## Five partitions with different jobs

Japan **training** supplies gradient updates. Japan **validation** controls stopping, checkpoint selection, and the raw confidence cutoff. Japan **calibration** teaches a second model how often retained detections are correct. Japan **test** measures performance on held-out source imagery. India **test** measures it on the target imagery. Keeping related frames together reduces opportunities for a model to see nearly the same road view during learning and testing.

**Distribution shift** means something about the distribution of images, labels, or their relationship changes. A score of 0.8 could correspond to different frequencies of correct detections in two domains. A country comparison measures the associations in those samples. Identifying the reason for a difference requires additional evidence.

## One logistic regression on confidence

Logistic regression takes a linear function of its inputs and passes it through the sigmoid function, which maps real numbers to probabilities. The outcome here is binary: did this detection match an annotation under the frozen rule? The input is just the detector's raw score.

First clip the score away from 0 and 1, then compute its log-odds, `x = log(p / (1-p))`. For p = 0.8 the odds are 4 to 1, and x is about 1.386. At p = 0.5 the log-odds are zero. Clipping at 0.000001 and 0.999999 keeps the formula finite. Platt scaling learns a slope a and intercept b so that `q = sigmoid(a*x + b)`. L2 regularization discourages a very large slope. The intercept shifts the overall confidence level.

A positive slope preserves the order of distinct unclipped scores. Rescoring changes how the probabilities read. The evaluation keeps the same boxes, matches, and membership determined by the raw threshold for both sets of scores.

## Reading the measurements

| Measurement | What it measures | What else you need |
|---|---|---|
| Precision | TP / (TP + FP). Of the emitted boxes above threshold, how many matched? | Recall shows how many actual objects were missed. |
| Recall | TP / (TP + FN). Of the annotated objects, how many were recovered? | Precision shows the false-alarm cost. |
| F1 | 2TP / (2TP + FP + FN), a balance of precision and recall at one cutoff. | A separate validation partition is needed to select that cutoff fairly. |
| mAP@0.5 | Average class AP using correct-class matches at IoU ≥ 0.5. Each AP summarizes the ranked precision-recall curve. | Calibration requires comparing the actual score values with outcomes. |
| Brier score | Average squared distance between a probability and the binary outcome. In a hypothetical matched detection, p = 0.8 contributes 0.04. An FP at 0.8 contributes 0.64. Lower is better. | The average alone cannot locate a problematic confidence range or account for missed objects. |
| Expected calibration error (ECE) | Within each confidence bin, compare mean confidence with the fraction matched. Average absolute gaps, weighting bins by their detection counts. Lower is better. | Inspect bin counts and diagrams. ECE hides the direction of each gap, and its value depends on binning. |
| AUROC | Probability that a randomly drawn TP ranks above a randomly drawn FP, counting a tie as one half. Higher means better discrimination. | AUROC alone cannot tell whether a score of 0.8 is accurate as a probability. |

On a reliability diagram, a bin at mean confidence 0.7 and observed TP fraction 0.5 falls below the diagonal. Its mean confidence exceeds its observed success rate by 0.2. The number of detections in that bin matters when interpreting the point.

## Paired uncertainty

Imagine drawing road-scene groups from a bag, with replacement, until the original number of groups is reached. Include all detections from each draw, even if that repeats a whole group. A group with zero retained detections still belongs in the bag. Compute each metric twice on the same draw, once with raw scores and once with calibrated scores. Subtract raw from calibrated. Pairing makes the difference compare the same road scenes.

This pilot takes 1,000 such draws per country. The 2.5th and 97.5th percentiles of the valid differences form the reported interval. A negative difference in Brier or ECE favors Platt. An interval spanning zero leaves the direction inconclusive under this procedure. These intervals describe sampling variability conditional on the detector and calibrator already fitted. Measuring variability from retraining would require additional runs.
