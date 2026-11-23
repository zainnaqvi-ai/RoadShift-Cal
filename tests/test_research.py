import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import brier_score_loss

from src.calibrate import fit_platt, log_odds, rescore
from src.evaluate import detection_table
from src.experiment import CLASSES, manifest, verify_freeze
from src.metrics import (ap101, bin_stats, brier, calibration_scores, group_multiplicities,
                         iou, match, paired_bootstrap, threshold_search)


def test_protocol_matches_tag():
    verify_freeze()


def test_iou_and_inclusive_matching():
    b = [0, 0, 2, 2]
    assert iou(b, [[0,0,1,2], [2,2,4,4], b]).tolist() == [.5, 0, 1]
    assert match([[0,0,1,2,.7,0]], [[*b,0]]).tolist() == [0]


def test_confidence_priority_ties_classes_and_unused_target():
    box = [0, 0, 2, 2]
    truth = [[*box, 0], [*box, 0]]
    boxes = [[*box, .4, 0], [*box, .8, 1], [*box, .6, 0], [*box, .6, 0]]
    assert match(boxes, truth).tolist() == [-1, -1, 0, 1]
    assert match(boxes, []).tolist() == [-1]*4
    assert len(match([], truth)) == 0


def test_threshold_grid_larger_tie_and_no_tp_stop():
    t, grid = threshold_search(np.array([.87, .30]), np.array([1,0]), 2)
    assert t == .87 and len(grid) == 99
    with pytest.raises(ValueError, match="no validation TP"):
        threshold_search(np.array([.009]), np.array([1]), 1)


def test_ap_uses_floor_and_missed_objects():
    assert ap101([1], 2) == pytest.approx(51/101)
    assert ap101([], 1) == 0 and ap101([], 0) is None
    pred = pd.DataFrame([["i",0,0,.8,0], ["i",1,0,.002,1]], columns=["id","index","cls","raw","tp"])
    counts = pd.DataFrame([["i","g",1,0,0,0]], columns=["id","group",*CLASSES])
    result = detection_table(pred, counts, .5)
    assert result["map50"] == .5 and result["classes_in_map"] == 1
    assert (result["tp"],result["fp"],result["fn"]) == (0,1,1)


def test_logit_clips_and_model_roundtrip():
    p = np.array([0., 1e-9, .2, .5, 1.])
    assert expit(log_odds(p)) == pytest.approx(np.clip(p, 1e-6, 1-1e-6))
    assert rescore(p, dict(intercept=0, slope=1)) == pytest.approx(expit(log_odds(p)))


def calibration_fixture(split):
    r = manifest(split)[0]
    return pd.DataFrame({"split":split, "id":r["id"], "group":r["group"],
                         "raw":[.01,.3,.4,.6,.8], "tp":[0,0,1,0,1]})


@pytest.mark.parametrize("split", ["japan_test", "india_test", "japan_validation", "japan_train"])
def test_fit_rejects_other_partitions_even_if_relabelled(split):
    frame = calibration_fixture(split)
    with pytest.raises(ValueError, match="membership"):
        fit_platt(frame, .2)
    frame["split"] = "japan_calibration"
    with pytest.raises(ValueError, match="membership"):
        fit_platt(frame, .2)


def test_calibration_membership_raw_floor_and_two_classes():
    data = calibration_fixture("japan_calibration")
    model = fit_platt(data, .2)
    assert model["n"] == 4 and model["tp"] == model["fp"] == 2
    assert model["slope"] > 0 and model["converged"]
    with pytest.raises(ValueError, match="both TP and FP"):
        fit_platt(data, .7)


def test_brier_reference():
    y, p = np.array([1, 0, 1]), np.array([.4,.9,.7])
    assert brier(y, p) == pytest.approx(brier_score_loss(y, p))
    assert brier([], []) is None


@pytest.mark.parametrize("k", [5, 10])
def test_ece_every_boundary_and_empty_bins(k):
    p = np.arange(k+1)/k
    y = np.zeros(k+1)
    ece, bins = bin_stats(y, p, k)
    assert [r["n"] for r in bins] == [1]*(k-1)+[2]
    assert ece == pytest.approx(.5)
    _, sparse = bin_stats(np.ones(2), np.array([np.nextafter(.2,0), .2]), k)
    j = int(.2*k)
    assert sparse[j-1]["n"] == sparse[j]["n"] == 1
    assert sparse[-1]["mean_confidence"] is None


def test_bootstrap_cluster_multiplicity_and_empty_image_groups():
    class FixedDraw:
        def integers(self, n, size):
            assert n == size == 3
            return np.array([0, 0, 2])
    mult = group_multiplicities(FixedDraw(), 3)
    # Frames A1 and A2 contribute together; group C has no detections.
    assert mult[[0,0,1]].tolist() == [2,2,0]
    y, p = np.array([0,1]), np.array([.4,.7])
    result = paired_bootstrap(["A","A","B","C"], ["A","A"], y,p,p)
    assert result["brier"]["groups"] == 3 and result["brier"]["valid"] < 950
    assert result["brier"]["ci95"] is None
    assert calibration_scores(np.array([1]),np.array([.2]))["auroc"] is None


def test_weighted_metrics_equal_explicit_cluster_repetition():
    y, p, w = np.array([0,1,0,1]), np.array([.3,.7,.8,.2]), np.array([2,2,1,0])
    assert calibration_scores(y,p,w) == pytest.approx(calibration_scores(np.repeat(y,w),np.repeat(p,w)))
