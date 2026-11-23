"""Lock the validation threshold, then fit one Japan-only calibration model."""
import argparse
import warnings

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src.experiment import CFG, CLASSES, load_json, manifest, save_json, sha, verify_freeze
from src.matched_data import population
from src.metrics import threshold_search
from src.predict import PLATT, THRESHOLD, database, provenance


def log_odds(p):
    eps = CFG["calibration"]["epsilon"]
    p = np.clip(np.asarray(p, dtype=float), eps, 1-eps)
    return np.log(p / (1-p))


def rescore(p, model):
    return expit(model["intercept"] + model["slope"]*log_odds(p))


def select():
    split = "japan_validation"
    pred, truth = population(split)
    value, grid = threshold_search(pred.raw.to_numpy(), pred.tp.to_numpy(), int(truth[CLASSES].sum().sum()))
    result = dict(value=value, source=provenance(split), predictions_sha256=sha(database(split)), grid=grid)
    if THRESHOLD.exists() and load_json(THRESHOLD) != result:
        raise ValueError("Frozen threshold evidence differs")
    save_json(THRESHOLD, result)
    print(f"Japan validation threshold = {value}")


def fit_platt(pred, threshold):
    allowed = {r["id"]: r["group"] for r in manifest("japan_calibration")}
    if set(pred["split"]) != {"japan_calibration"} or not (pred["id"].map(allowed) == pred["group"]).all():
        raise ValueError("Calibration fitting requires Japan calibration membership")
    retained = pred.loc[pred.raw >= threshold]
    y = retained.tp.to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("Protocol stop: Platt fitting requires both TP and FP")
    settings = CFG["calibration"]
    clf = LogisticRegression(C=settings["C"], solver=settings["solver"], max_iter=settings["max_iter"],
                             penalty="l2", tol=1e-4, fit_intercept=True, random_state=CFG["seed"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        clf.fit(log_odds(retained.raw)[:, None], y)
    return dict(slope=float(clf.coef_[0, 0]), intercept=float(clf.intercept_[0]),
                n=len(y), tp=int(y.sum()), fp=int(len(y)-y.sum()), images_with_detections=retained.id.nunique(),
                iterations=int(clf.n_iter_[0]), converged=True, settings=settings)


def fit():
    split = "japan_calibration"
    t = load_json(THRESHOLD)
    if t["source"] != provenance("japan_validation") or t["predictions_sha256"] != sha(database("japan_validation")):
        raise ValueError("Invalid threshold provenance")
    source = dict(source=provenance(split), predictions_sha256=sha(database(split)),
                  threshold=t["value"], threshold_sha256=sha(THRESHOLD))
    if PLATT.exists():
        if any(load_json(PLATT).get(k) != v for k, v in source.items()):
            raise ValueError("Existing calibrator provenance differs")
        print("Reusing fitted Platt model")
        return
    pred, _ = population(split)
    model = {**fit_platt(pred, t["value"]), **source}
    save_json(PLATT, model)
    print(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("threshold", "fit"))
    args = parser.parse_args()
    verify_freeze()
    (select if args.step == "threshold" else fit)()
