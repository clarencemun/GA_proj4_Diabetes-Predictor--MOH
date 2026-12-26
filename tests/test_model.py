import numpy as np
import pytest

from diabetes_risk.data import load_data, split_data
from diabetes_risk.features import MODEL_FEATURES, TARGET, make_input_row
from diabetes_risk.model import RiskModel


@pytest.fixture(scope="module")
def model():
    return RiskModel.load()


@pytest.fixture(scope="module")
def splits():
    return split_data(load_data())


def person(**overrides):
    answers = dict.fromkeys(MODEL_FEATURES, 0)
    answers.update(Age=6, BMI=24.0, GenHlth=2, PhysActivity=1, Fruits=1, Veggies=1)
    answers.update(overrides)
    return make_input_row(answers)


def test_splits_are_disjoint_and_stratified(splits):
    train, val, test = splits.train, splits.val, splits.test
    assert not set(train.index) & set(val.index)
    assert not set(train.index) & set(test.index)
    assert not set(val.index) & set(test.index)
    assert len(train) + len(val) + len(test) == 253_680
    rates = [part[TARGET].mean() for part in (train, val, test)]
    assert max(rates) - min(rates) < 0.001


def test_model_uses_only_self_reportable_features(model):
    assert model.features == MODEL_FEATURES
    assert not {"Income", "Education"} & set(model.features)


def test_saved_model_reproduces_reported_test_auc(model, splits):
    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(splits.test[TARGET], model.predict_proba(splits.test))
    assert auc == pytest.approx(model.meta["test_summary"]["roc_auc"], abs=1e-6)
    assert auc > 0.80


def test_probabilities_are_calibrated_to_real_prevalence(model, splits):
    prob = model.predict_proba(splits.test)
    assert prob.mean() == pytest.approx(splits.test[TARGET].mean(), abs=0.01)


def test_risk_rises_with_bmi(model):
    probs = [float(model.predict_proba(person(BMI=bmi))[0]) for bmi in (20, 25, 30, 35, 40)]
    assert probs == sorted(probs)
    assert probs[-1] > 2 * probs[0]


def test_risk_rises_with_age_and_conditions(model):
    young = float(model.predict_proba(person(Age=1))[0])
    old = float(model.predict_proba(person(Age=10))[0])
    old_with_bp = float(model.predict_proba(person(Age=10, HighBP=1, HighChol=1))[0])
    assert young < old < old_with_bp


def test_bmi_outside_training_range_is_clipped(model):
    assert model.predict_proba(person(BMI=75))[0] == pytest.approx(model.predict_proba(person(BMI=60))[0])


def test_explanation_adds_up_for_the_additive_model(model):
    row = person(Age=11, BMI=34, HighBP=1, GenHlth=4, PhysActivity=0)
    explanation = model.explain(row)
    assert set(explanation["feature"]) == set(MODEL_FEATURES)

    def log_odds(frame):
        p = float(model.predict_proba(frame)[0])
        return np.log(p / (1 - p))

    reference = make_input_row(model.reference)
    assert explanation["contribution"].sum() == pytest.approx(log_odds(row) - log_odds(reference), abs=1e-6)
    top = explanation.iloc[0]
    assert top["contribution"] > 0


def test_flag_matches_threshold(model, splits):
    sample = splits.test.head(500)
    assert (model.flag(sample) == (model.predict_proba(sample) >= model.threshold)).all()
