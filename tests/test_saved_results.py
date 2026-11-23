"""Integration checks for completed artifacts, using predictions already on disk."""
import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.calibrate import rescore
from src.experiment import BEST, CLASSES, RESULTS, ROOT, load_json, manifest, sha
from src.matched_data import population
from src.predict import PLATT, THRESHOLD, database

pytestmark = pytest.mark.skipif(not (RESULTS / "metrics.json").is_file(), reason="Held-out evaluation pending")


def test_frozen_model_and_fitting_records():
    training = load_json(RESULTS / "training/training.json")
    assert sha(BEST) == training["best_sha256"] == sha(RESULTS / "training/run/weights/best.pt")
    epochs = training["epochs"]
    assert all(e["amp"] for e in epochs) and len(epochs) <= 8
    assert max(epochs, key=lambda e:(e["fitness"],e["epoch"]))["epoch"] == training["best_epoch"]
    t = load_json(THRESHOLD)
    assert max((r["f1"],r["threshold"]) for r in t["grid"] if r["f1"] is not None)[1] == t["value"]
    fit = load_json(PLATT)
    assert fit["source"]["split"] == "japan_calibration" and t["source"]["split"] == "japan_validation"
    assert fit["source"]["checkpoint_sha256"] == training["best_sha256"]
    assert fit["threshold_sha256"] == sha(THRESHOLD)
    p, _ = population("japan_calibration")
    retained = p[p.raw >= t["value"]]
    assert (len(retained), retained.tp.sum()) == (fit["n"], fit["tp"])


@pytest.mark.parametrize("split", ["japan_test","india_test"])
def test_heldout_artifact_against_raw_cache(split):
    fit = load_json(PLATT)
    results = load_json(RESULTS / "metrics.json")["domains"][split]
    audited = load_json(ROOT / "results/phase1/audit.json")["splits"][split]
    rows = manifest(split)
    with closing(sqlite3.connect(database(split).as_uri()+"?mode=ro",uri=True)) as db:
        all_rows = db.execute("SELECT image_id,boxes FROM predictions").fetchall()
    assert {r["id"] for r in rows} == {r[0] for r in all_rows}
    assert sum(len(json.loads(b)) for _,b in all_rows) == results["floor_detections"]
    raw, truth = population(split)
    expected = raw[raw.raw>=fit["threshold"]].reset_index(drop=True)
    saved = pd.read_csv(RESULTS / "predictions" / f"{split}_operating.csv.gz", float_precision="round_trip")
    pd.testing.assert_frame_equal(expected, saved[expected.columns], check_dtype=False)
    assert np.allclose(rescore(saved.raw,fit), saved.platt, rtol=1e-14)
    distinct_claims = saved[saved.tp==1][["id","matched_target"]]
    assert not distinct_claims.duplicated().any()
    det = results["detection"]
    assert det["tp"] + det["fp"] == len(saved)
    assert det["tp"] + det["fn"] == results["boxes"] == int(truth[CLASSES].sum().sum())
    for i, cls in enumerate(CLASSES):
        support = det["per_class"][cls]
        assert support["boxes"] == truth[cls].sum()
        for field in ("boxes","images","groups","low_support"):
            assert support[field] == audited["classes"][cls][field]
        ranked = raw[raw.cls==i].sort_values(["raw","id","index"],ascending=[False,True,True])
        cumulative = ranked.tp.cumsum().to_numpy()
        precision = cumulative / np.arange(1,len(cumulative)+1)
        if support["boxes"]:
            ap = np.mean([np.max(precision[100*cumulative >= level*support["boxes"]],initial=0)
                          for level in range(101)])
            assert ap == pytest.approx(support["ap50"])
    for method in ("raw","platt"):
        y, p = saved.tp.to_numpy(), saved[method].to_numpy()
        scores = results["scores"][method]
        if len(p):
            assert brier_score_loss(y,p) == pytest.approx(scores["brier"])
        if len(np.unique(y))==2:
            assert roc_auc_score(y,p) == pytest.approx(scores["auroc"])
        for k in (5,10):
            bins = results["bins"][method][str(k)]
            assert sum(r["n"] for r in bins) == len(p)
            if len(p):
                gap = sum(r["n"]*abs(r["fraction_tp"]-r["mean_confidence"]) for r in bins if r["n"])/len(p)
                assert gap == pytest.approx(scores[f"ece{k}"])
    assert results["groups"] == len({r["group"] for r in rows})
    if split == "india_test":
        assert det["per_class"]["D10"]["low_support"] and det["per_class"]["D10"]["boxes"] == 2


@pytest.mark.parametrize("split", ["japan_test","india_test"])
def test_bootstrap_intervals_from_independent_group_totals(split):
    """Compare detection-row reweighting with a separate group-sum calculation."""
    expected = load_json(RESULTS / "metrics.json")["domains"][split]["paired"]
    data = pd.read_csv(RESULTS / "predictions" / (split+"_operating.csv.gz"), float_precision="round_trip")
    groups = sorted({r["group"] for r in manifest(split)})
    n = len(groups)
    row_group = np.array([groups.index(g) for g in data.group], dtype=int)
    rng = np.random.default_rng(2027)
    draws = rng.choice(n, size=(1000,n), replace=True)
    repetitions = np.array([np.bincount(draw, minlength=n) for draw in draws])
    sizes = repetitions @ np.bincount(row_group, minlength=n)
    valid = sizes > 0
    y = data.tp.to_numpy()
    reference = {}
    for method in ("raw","platt"):
        p = data[method].to_numpy()
        by_group = np.bincount(row_group, weights=(p-y)**2, minlength=n)
        reference[method] = {"brier": (repetitions[valid] @ by_group)/sizes[valid]}
        for k in (5, 10):
            by_bin = np.zeros((n,k))
            bin_id = np.digitize(p, np.arange(1,k)/k)
            np.add.at(by_bin,(row_group,bin_id),p-y)
            residual = repetitions[valid] @ by_bin
            reference[method][f"ece{k}"] = np.abs(residual).sum(axis=1)/sizes[valid]
    for key in reference["raw"]:
        delta = reference["platt"][key]-reference["raw"][key]
        assert expected[key]["valid"] == valid.sum()
        if valid.sum() >= 950 and n >= 2:
            assert np.quantile(delta,[.025,.975]) == pytest.approx(expected[key]["ci95"], abs=1e-12)
        else:
            assert expected[key]["ci95"] is None
