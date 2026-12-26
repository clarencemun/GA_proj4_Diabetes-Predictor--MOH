import numpy as np
import pandas as pd
import pytest

from diabetes_risk.baseline_score import points_score
from diabetes_risk.metrics import (
    calibration,
    operating_point,
    ppv_at_prevalence,
    threshold_for_sensitivity,
)


def test_operating_point_counts():
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    score = [0.9, 0.8, 0.1, 0.7, 0.2, 0.2, 0.1, 0.1]
    point = operating_point(y, score, 0.5)
    assert (point["tp"], point["fn"], point["fp"], point["tn"]) == (2, 1, 1, 4)
    assert point["sensitivity"] == pytest.approx(2 / 3)
    assert point["specificity"] == pytest.approx(4 / 5)
    assert point["ppv"] == pytest.approx(2 / 3)
    assert point["flagged_fraction"] == pytest.approx(3 / 8)


def test_threshold_reaches_target_sensitivity():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.2
    score = rng.normal(loc=y.astype(float), scale=1.0)
    threshold = threshold_for_sensitivity(y, score, 0.80)
    assert operating_point(y, score, threshold)["sensitivity"] >= 0.80
    # ...and is the highest threshold that does.
    assert operating_point(y, score, threshold + 1e-3)["sensitivity"] < 0.80 + 1e-3


def test_ppv_falls_with_prevalence_at_fixed_sensitivity_and_specificity():
    # The original project read this effect as the model getting worse.
    assert ppv_at_prevalence(0.8, 0.7, 0.5) == pytest.approx(0.727, abs=1e-3)
    assert ppv_at_prevalence(0.8, 0.7, 0.14) == pytest.approx(0.303, abs=1e-3)


def test_calibration_of_perfectly_calibrated_scores():
    rng = np.random.default_rng(1)
    prob = rng.uniform(0.02, 0.6, 40_000)
    y = rng.random(40_000) < prob
    cal = calibration(y, prob)
    assert cal["slope"] == pytest.approx(1.0, abs=0.05)
    assert cal["intercept"] == pytest.approx(0.0, abs=0.06)


def test_points_score():
    people = pd.DataFrame(
        {
            "Age": [1, 5, 8, 13],
            "BMI": [22, 27, 33, 45],
            "Sex": [0, 1, 0, 1],
            "HighBP": [0, 0, 1, 1],
            "PhysActivity": [1, 1, 0, 0],
        }
    )
    assert points_score(people).tolist() == [0, 3, 6, 9]
