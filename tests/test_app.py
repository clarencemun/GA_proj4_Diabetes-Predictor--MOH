from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


def run_app(**inputs) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    numbers = {w.label: w for w in at.number_input}
    for label, value in inputs.get("numbers", {}).items():
        numbers[label].set_value(value)
    radios = {w.key: w for w in at.radio if w.key}
    for key in inputs.get("yes", []):
        radios[key].set_value("Yes")
    at.button[0].click().run()
    assert not at.exception
    return at


def estimate(at: AppTest) -> float:
    metric = next(m for m in at.metric if m.label == "Estimated probability")
    return float(metric.value.rstrip("%"))


def shown_bmi(at: AppTest) -> float:
    return float(next(m for m in at.metric if m.label == "Your BMI").value)


def test_no_result_before_submitting():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert not at.metric


def test_default_answers_give_a_low_estimate():
    at = run_app()
    assert estimate(at) < 12
    assert at.success  # below the screening threshold


def test_weight_changes_the_estimate():
    # The original app always scored a BMI of 22.5 whatever was entered.
    light = run_app(numbers={"Weight (kg)": 60.0})
    heavy = run_app(numbers={"Weight (kg)": 110.0})
    assert shown_bmi(heavy) == pytest.approx(110 / 1.68**2, abs=0.1)
    assert estimate(heavy) > estimate(light)


def test_age_changes_the_estimate():
    assert estimate(run_app(numbers={"Age (years)": 70})) > estimate(run_app(numbers={"Age (years)": 25}))


def test_high_risk_answers_are_flagged():
    at = run_app(numbers={"Age (years)": 68, "Weight (kg)": 100.0}, yes=["highbp", "highchol"])
    assert estimate(at) > 30
    assert at.info  # above the screening threshold
    assert not at.success
