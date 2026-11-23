# Explaining RoadShift-Cal aloud

## About 20 seconds

**Draft for the researcher to rewrite.**

RoadShift-Cal asks whether a detector's confidence correction travels from Japanese roads to Indian roads. The correction lowered both primary error measures in Japan and raised both in India. The uncertainty intervals included zero in both countries, so the pilot gives no clear evidence that the correction transfers.

## About 60 seconds

**Draft for the researcher to rewrite.**

When a detector draws a box around a crack, it also gives that box a confidence score. The question here was whether a correction learned from Japanese roads makes those scores more trustworthy on Indian roads.

The experiment trained a small YOLO detector on 700 Japanese images. A separate Japanese validation set selected the cutoff. Then a logistic regression learned from 670 Japanese calibration detections, using whether each box matched a real annotation.

On the Indian test set, only 12 of the 177 retained boxes matched. The Brier score went from about 0.068 to 0.075 after correction, where lower is better. Ten-bin calibration error also rose. Both intervals included zero. The point estimates went the other way in Japan, but its primary intervals also included zero. Those numbers leave the transfer question open for this detector.

## About two minutes

**Draft for the researcher to rewrite.**

Imagine a road-damage detector says a box has 80 percent confidence. One way to check that claim is to gather boxes with similar scores and see how often they match the annotations. RoadShift-Cal asks a second question. If you learn how to correct those scores on Japanese roads, what happens when you apply exactly the same correction on Indian roads?

The experiment used four damage classes from RDD2022. It kept visually related frames together before splitting the data. A pretrained YOLOv8n detector was fine-tuned once on 700 Japanese images. A separate set of 120 Japanese images supplied the checkpoint and the operating cutoff of 0.04. For a prediction to count as correct, it had to have the right class, cover enough of the annotated object, and claim an object that a higher-scoring box had not already claimed.

The confidence correction was a logistic regression fitted on a third Japanese partition. It received 670 retained boxes, of which 93 matched. The detector's boxes and the cutoff were then fixed for both test sets.

On the Japanese test images, 88 of 645 retained detections matched. Ten-bin calibration error fell from about 0.056 to 0.026. On the Indian images, 12 of 177 matched, and that error rose from about 0.043 to 0.067. To quantify uncertainty, the analysis resampled whole groups of images and compared both scoring methods on each identical draw. All four primary intervals for Brier and ten-bin error included zero. The five-bin sensitivity check did favor the correction in Japan.

The Indian detector also missed 400 of 412 annotated objects. That count matters because missed objects never receive a score to correct. The report makes the detection counts, confidence errors and uncertainty visible together.
