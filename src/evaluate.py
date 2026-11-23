"""Compute the prespecified held-out metrics using saved detections only."""
import numpy as np

from src.calibrate import rescore
from src.experiment import CFG, CLASSES, FROZEN, RESULTS, load_json, save_json, sha, verify_freeze
from src.matched_data import population
from src.metrics import ap101, bin_stats, calibration_scores, paired_bootstrap
from src.predict import PLATT, THRESHOLD, database, provenance


def detection_table(pred, truth, t):
    classes = {}
    for i, name in enumerate(CLASSES):
        ranked = pred.loc[pred.cls == i].sort_values(["raw", "id", "index"], ascending=[False, True, True])
        kept = ranked.loc[ranked.raw >= t]
        found = int(kept.tp.sum())
        n = int(truth[name].sum())
        positive = truth.loc[truth[name] > 0]
        classes[name] = dict(ap50=ap101(ranked.tp.to_numpy(), n), tp=found, fp=len(kept)-found, fn=n-found,
                             precision=found/len(kept) if len(kept) else None, recall=found/n if n else None,
                             images=len(positive), image_pct=100*len(positive)/len(truth), boxes=n,
                             groups=positive.group.nunique(), low_support=positive.group.nunique()<10 or n<20)
    tp, fp, fn = (sum(row[k] for row in classes.values()) for k in ("tp", "fp", "fn"))
    aps = [r["ap50"] for r in classes.values() if r["ap50"] is not None]
    return dict(map50=float(np.mean(aps)) if aps else None, classes_in_map=len(aps), tp=tp, fp=fp, fn=fn,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None, per_class=classes)


def evaluate(split, model):
    pred, truth = population(split)
    kept = pred.loc[pred.raw >= model["threshold"]].copy()
    raw, y = kept.raw.to_numpy(dtype=float), kept.tp.to_numpy(dtype=int)
    calibrated = rescore(raw, model)
    kept["platt"] = calibrated
    kept.to_csv(RESULTS / "predictions" / (split + "_operating.csv.gz"), index=False,
                compression={"method": "gzip", "mtime": 0})
    scores, bins = {}, {}
    for method, p in (("raw", raw), ("platt", calibrated)):
        scores[method] = calibration_scores(y, p)
        bins[method] = {k: bin_stats(y, p, k)[1] for k in (10, 5)}
    boot = paired_bootstrap(truth.group, kept.group, y, raw, calibrated, CFG["bootstrap_repetitions"])
    for key, data in boot.items():
        a, b = scores["raw"][key], scores["platt"][key]
        data["delta"] = b-a if a is not None and b is not None else None
    return dict(images=len(truth), groups=truth.group.nunique(), boxes=int(truth[CLASSES].sum().sum()),
                images_multiclass=int(((truth[CLASSES]>0).sum(axis=1)>1).sum()),
                images_without_targets=int((truth[CLASSES].sum(axis=1)==0).sum()),
                floor_detections=len(pred), operating_detections=len(kept),
                images_with_operating_detections=kept.id.nunique(), predictions_sha256=sha(database(split)),
                detection=detection_table(pred, truth, model["threshold"]), scores=scores, bins=bins, paired=boot)


def main():
    verify_freeze()
    model = load_json(PLATT)
    t = load_json(THRESHOLD)
    if (model["threshold_sha256"] != sha(THRESHOLD) or model["threshold"] != t["value"] or
            model["source"] != provenance("japan_calibration") or
            model["predictions_sha256"] != sha(database("japan_calibration")) or
            t["source"] != provenance("japan_validation") or
            t["predictions_sha256"] != sha(database("japan_validation"))):
        raise ValueError("Invalid fit/threshold provenance")
    results = dict(protocol_commit=FROZEN, calibrator=model, threshold=t["value"],
                   bootstrap_seed=CFG["seed"], difference="Platt minus raw")
    results["domains"] = {s: evaluate(s, model) for s in ("japan_test", "india_test")}
    save_json(RESULTS / "metrics.json", results)


if __name__ == "__main__":
    main()
