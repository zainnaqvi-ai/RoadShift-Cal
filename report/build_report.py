"""Build the two-page brief from frozen results. Requires reportlab and Pillow."""
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(os.environ.get("ROADSHIFT_OUTPUT_DIR", str(ROOT))).resolve()
R = OUTPUT / "results"
M = json.loads((R / "metrics.json").read_text())
TRAIN = json.loads((R / "training/training.json").read_text())
D = M["domains"]
W, H = A4
L, RIGHT = 44, W-44
INK, BLUE, MUTED = map(colors.HexColor, ("#172d3d", "#225c86", "#465866"))
(OUTPUT / "report").mkdir(parents=True, exist_ok=True)
PDF = canvas.Canvas(str(OUTPUT / "report/research_report.pdf"), pagesize=A4)
PDF.setTitle("RoadShift-Cal | Confidence reliability under visual domain shift")
PDF.setAuthor("RoadShift-Cal research pilot | Codex-assisted implementation")


def line(text, x, y, size=10, bold=False, color=INK):
    PDF.setFillColor(color)
    PDF.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    PDF.drawString(x, H-y, text)


def paragraph(text, top, size=10, leading=14):
    p = Paragraph(escape(text), ParagraphStyle("body", fontName="Helvetica", fontSize=size,
                                               leading=leading, textColor=INK))
    _, height = p.wrap(RIGHT-L, H)
    p.drawOn(PDF, L, H-top-height)
    return top+height


def table(top, headings, rows, widths, size=9, height=23):
    for i, row in enumerate([headings, *rows]):
        y = top+i*height
        if i == 0 or i % 2 == 0:
            PDF.setFillColor(colors.HexColor("#e2edf3" if i == 0 else "#f3f6f7"))
            PDF.rect(L, H-y-height, sum(widths), height, stroke=0, fill=1)
        x = L
        for width, cell in zip(widths, row):
            line(str(cell), x+5, y+height*.67, size, i == 0)
            x += width
    return top+(len(rows)+1)*height


def footer(page):
    PDF.setStrokeColor(colors.HexColor("#c5cfd5"))
    PDF.line(L, 39, RIGHT, 39)
    line("RoadShift-Cal  /  frozen protocol-v1  /  bed79f8", L, H-24, 8, color=MUTED)
    PDF.drawRightString(RIGHT, 24, f"{page} / 2")
    PDF.showPage()


def fmt(v):
    return "NA" if v is None else f"{v:.4f}"


def first_page():
    line("ROADSHIFT-CAL   /   RESEARCH PILOT", L, 46, 9, True, BLUE)
    line("Confidence reliability of road-damage detection", L, 86, 21, True)
    line("under visual domain shift", L, 112, 21, True)
    bottom = paragraph("Does a confidence correction fitted on Japanese road imagery remain reliable "
                       "when the same detector encounters Indian road imagery?", 131, 12, 16)
    line("Study design", L, bottom+34, 14, True)
    bottom = paragraph("Official RDD2022 training images and Pascal VOC annotations were grouped by visual "
                       "similarity before splitting. Japan supplied 700 training, 120 validation, 200 calibration "
                       "and 200 final-test images. India supplied 450 final-test images. The classes were "
                       "longitudinal cracks (D00), transverse cracks (D10), alligator cracks (D20) and potholes (D40).",
                       bottom+45)
    bottom = paragraph(f"One pretrained YOLOv8n was fine-tuned at 416 pixels, batch 4, with AdamW, AMP "
                       f"and seed 2027. Epoch {TRAIN['best_epoch']} of {len(TRAIN['epochs'])} supplied the best "
                       f"Japanese validation fitness. The raw cutoff maximizing validation F1 was {M['threshold']:.2f}.",
                       bottom+9)
    bottom = paragraph("FP32 inference used square letterboxing, a 0.001 score floor and class-aware NMS at "
                       "IoU 0.70, capped at 300 boxes per image. Each prediction claimed at most one annotation "
                       "of the same class at IoU >= 0.50, in descending raw score order.", bottom+9)
    line("Held-out detection", L, bottom+30, 14, True)
    rows = []
    for domain, v in D.items():
        det = v["detection"]
        rows.append([domain.split("_")[0].title(), v["boxes"], fmt(det["map50"]), fmt(det["precision"]),
                     fmt(det["recall"]), det["tp"], det["fp"], det["fn"]])
    bottom = table(bottom+41, ["Domain","GT boxes","mAP50","Precision","Recall","TP","FP","FN"], rows,
                   [75,70,72,75,69,47,47,51])
    bottom = paragraph("mAP50 averages 101-point interpolated AP over all four classes using detections down "
                       "to the score floor. Precision, recall and counts use the locked operating cutoff.", bottom+7,9,12)
    line("Indian annotation support and performance", L, bottom+28, 14, True)
    rows = []
    for cls, v in D["india_test"]["detection"]["per_class"].items():
        rows.append([cls + (" *" if v["low_support"] else ""),v["images"],v["groups"],v["boxes"],
                     fmt(v["ap50"]),fmt(v["precision"]),fmt(v["recall"])])
    bottom = table(bottom+38, ["Class","Images","Groups","GT boxes","AP50","Precision","Recall"],
                   rows, [62,64,65,76,76,80,83],height=20)
    bottom = paragraph("* D10 occurs in two images from two groups, with two boxes. Its per-class "
                       "numbers are descriptive only. Across the 450 Indian images, 48 contain multiple target "
                       "classes and 239 contain zero target boxes.", bottom+8,9,12)
    paragraph("Data: Arya et al., RDD2022, doi:10.6084/m9.figshare.21431547.v1. "
              "Protocol, manifests, per-class counts and prediction caches accompany this report.", bottom+10,8.5,12)
    footer(1)


def second_page():
    line("ROADSHIFT-CAL   /   HELD-OUT CONFIDENCE", L, 44, 9, True, BLUE)
    line("Does the confidence correction transfer?", L, 77, 21, True)
    m = M["calibrator"]
    bottom = paragraph(f"Japan calibration supplied {m['n']} retained detections ({m['tp']} TP, {m['fp']} FP). "
                       f"The fitted model was sigmoid({m['slope']:.4f} x {m['intercept']:+.4f}), where x is "
                       "log-odds of the raw score clipped to [0.000001, 0.999999]. L2 logistic regression used C = 1 and lbfgs. "
                       "Both methods scored exactly the same retained boxes.", 94, 9.5, 13)
    rows = []
    for domain, v in D.items():
        for key, name in (("brier","Brier"),("ece10","ECE 10"),("ece5","ECE 5"),("auroc","AUROC")):
            pair = v["paired"][key]
            ci = pair["ci95"]
            rows.append([domain.split("_")[0].title() if key=="brier" else "",name,
                         fmt(v["scores"]["raw"][key]),fmt(v["scores"]["platt"][key]),fmt(pair["delta"]),
                         "NA" if ci is None else f"[{fmt(ci[0])}, {fmt(ci[1])}]"])
    bottom = table(bottom+12, ["Domain","Metric","Raw","Platt","Delta","Paired 95% CI"], rows,
                   [65,75,67,66,65,168],height=17.5)
    bottom = paragraph("Delta is Platt minus raw. Negative values favor Platt for Brier and ECE. The primary "
                       "comparisons are Brier and 10-bin ECE. ECE 5 is a sensitivity check. AUROC measures ranking.",
                       bottom+6,9,12)
    primary = [v["paired"][k]["ci95"] for v in D.values() for k in ("brier","ece10")]
    if all(ci is not None and ci[0] <= 0 <= ci[1] for ci in primary):
        bottom = paragraph("All four primary intervals include zero. The change in each primary metric "
                           "is therefore inconclusive in both countries.", bottom+3,9,12)
    sensitivity = D["japan_test"]["paired"]["ece5"]["ci95"]
    if sensitivity is not None and sensitivity[1] < 0:
        bottom = paragraph("The five-bin sensitivity check supports a decrease in Japanese ECE.",
                           bottom+2,9,12)
    figwidth, figheight = 414, 233
    PDF.drawImage(str(R / "figures/reliability-10.png"), (W-figwidth)/2, H-bottom-figheight-4,
                  width=figwidth, height=figheight, preserveAspectRatio=True, mask="auto")
    bottom += figheight+6
    bottom = paragraph("Ten equal-width bins. Points show mean confidence and observed match frequency. "
                       "Bars show bin counts. Empty bins carry zero weight. Each country's 1,000 paired draws "
                       "resampled complete scene groups, including groups with zero retained detections. The "
                       "intervals condition on this fitted detector and calibrator.", bottom+2,8.7,11.5)
    for label in ("Discussion", "Limitations"):
        line(label, L, bottom+22, 11, True)
        line("Reserved for the researcher.", L+88, bottom+22, 9, color=MUTED)
        bottom += 23
    paragraph("Codex assisted with implementation, testing, data processing, analysis, numerical tables, "
              "figures and report preparation. Experimental verification and scientific interpretation remain "
              "the researcher's responsibility.", bottom+13,8.5,11.5)
    footer(2)


if __name__ == "__main__":
    first_page()
    second_page()
    PDF.save()
