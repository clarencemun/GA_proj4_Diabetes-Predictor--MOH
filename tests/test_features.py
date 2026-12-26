import pytest

from diabetes_risk.features import (
    AGE_BANDS,
    MODEL_FEATURES,
    age_code_from_years,
    bmi_from_height_weight,
    make_input_row,
)


@pytest.mark.parametrize(
    ("years", "code"),
    [(18, 1), (24, 1), (25, 2), (29, 2), (30, 3), (44, 5), (45, 6), (64, 9), (65, 10), (79, 12), (80, 13), (101, 13)],
)
def test_age_code_matches_survey_bands(years, code):
    assert age_code_from_years(years) == code
    low = AGE_BANDS[code].split("-")[0].split()[0]
    assert years >= int(low)


def test_age_under_18_rejected():
    with pytest.raises(ValueError):
        age_code_from_years(17)


def test_bmi():
    assert bmi_from_height_weight(70, 175) == pytest.approx(22.86, abs=0.01)
    with pytest.raises(ValueError):
        bmi_from_height_weight(70, 0)


def _answers(**overrides):
    answers = dict.fromkeys(MODEL_FEATURES, 0)
    answers.update(Age=5, BMI=24.0, GenHlth=2)
    answers.update(overrides)
    return answers


def test_input_row_has_model_columns_in_order():
    row = make_input_row(_answers())
    assert list(row.columns) == MODEL_FEATURES
    assert len(row) == 1


@pytest.mark.parametrize(
    "bad",
    [{"Age": 42}, {"GenHlth": 0}, {"HighBP": 2}, {"PhysHlth": 31}, {"BMI": 250}],
)
def test_input_row_rejects_wrongly_encoded_answers(bad):
    # Age=42 is the original app's bug: years passed where a band code belongs.
    with pytest.raises(ValueError):
        make_input_row(_answers(**bad))


def test_input_row_rejects_missing_answers():
    answers = _answers()
    del answers["Sex"]
    with pytest.raises(ValueError, match="Sex"):
        make_input_row(answers)
