"""Single source of truth for the feature schema.

Training, evaluation and the Streamlit app all import from here, so the
encoding a user's answers receive is the encoding the model was trained on.
"""

from __future__ import annotations

import pandas as pd

TARGET = "Diabetes_binary"

# BRFSS `_AGEG5YR` codes: five-year bands.
AGE_BANDS: dict[int, str] = {
    1: "18-24",
    2: "25-29",
    3: "30-34",
    4: "35-39",
    5: "40-44",
    6: "45-49",
    7: "50-54",
    8: "55-59",
    9: "60-64",
    10: "65-69",
    11: "70-74",
    12: "75-79",
    13: "80 or older",
}

# BRFSS `GENHLTH`: self-rated general health (1 is best).
GENERAL_HEALTH: dict[int, str] = {
    1: "Excellent",
    2: "Very good",
    3: "Good",
    4: "Fair",
    5: "Poor",
}

BINARY_FEATURES = [
    "Sex",  # 0 = female, 1 = male
    "HighBP",
    "HighChol",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "DiffWalk",
]
DAY_COUNT_FEATURES = ["MentHlth", "PhysHlth"]  # days out of the past 30

# Features the deployed model uses: things a person can report about their own
# health and habits.
MODEL_FEATURES = ["Age", "BMI", "GenHlth", *BINARY_FEATURES, *DAY_COUNT_FEATURES]

# Left out of the deployed model on purpose. Income and education are not
# health behaviours, and a public tool should not score people on them. The
# other three describe access to (US) healthcare rather than risk: people with
# diagnosed diabetes get their cholesterol checked *because* they are diabetic.
EXCLUDED_FEATURES = ["Income", "Education", "AnyHealthcare", "NoDocbcCost", "CholCheck"]

ALL_FEATURES = [*MODEL_FEATURES, *EXCLUDED_FEATURES]

# The model was trained on BMI between these bounds (the survey's range is 12-98,
# but fewer than 1 in 500 respondents fall outside 15-60).
BMI_MIN, BMI_MAX = 15.0, 60.0

FEATURE_LABELS: dict[str, str] = {
    "Age": "Age",
    "BMI": "BMI",
    "GenHlth": "Self-rated general health",
    "Sex": "Sex",
    "HighBP": "High blood pressure",
    "HighChol": "High cholesterol",
    "Smoker": "Smoked 100+ cigarettes in lifetime",
    "Stroke": "History of stroke",
    "HeartDiseaseorAttack": "Heart disease or heart attack",
    "PhysActivity": "Physical activity in past 30 days",
    "Fruits": "Eats fruit daily",
    "Veggies": "Eats vegetables daily",
    "HvyAlcoholConsump": "Heavy alcohol consumption",
    "DiffWalk": "Difficulty walking or climbing stairs",
    "MentHlth": "Days of poor mental health (past 30)",
    "PhysHlth": "Days of poor physical health (past 30)",
}


def bmi_from_height_weight(weight_kg: float, height_cm: float) -> float:
    """Body mass index from weight in kilograms and height in centimetres."""
    if weight_kg <= 0 or height_cm <= 0:
        raise ValueError("weight and height must be positive")
    return weight_kg / (height_cm / 100.0) ** 2


def age_code_from_years(age_years: int) -> int:
    """Map an age in years to the BRFSS five-year age-band code (1-13)."""
    if age_years < 18:
        raise ValueError("the survey covers adults aged 18 and over")
    if age_years < 25:
        return 1
    return min(13, (age_years - 25) // 5 + 2)


def make_input_row(answers: dict[str, float]) -> pd.DataFrame:
    """Validate one person's answers and return them as a one-row model input.

    `answers` must contain every name in `MODEL_FEATURES`, already encoded the
    way the survey encodes them (see the constants above).
    """
    missing = [f for f in MODEL_FEATURES if f not in answers]
    if missing:
        raise ValueError(f"missing answers: {missing}")

    row = {f: float(answers[f]) for f in MODEL_FEATURES}
    if row["Age"] not in AGE_BANDS:
        raise ValueError(f"Age must be a band code 1-13, got {row['Age']}")
    if row["GenHlth"] not in GENERAL_HEALTH:
        raise ValueError(f"GenHlth must be 1-5, got {row['GenHlth']}")
    for f in BINARY_FEATURES:
        if row[f] not in (0.0, 1.0):
            raise ValueError(f"{f} must be 0 or 1, got {row[f]}")
    for f in DAY_COUNT_FEATURES:
        if not 0 <= row[f] <= 30:
            raise ValueError(f"{f} must be between 0 and 30 days, got {row[f]}")
    if not 10 <= row["BMI"] <= 100:
        raise ValueError(f"BMI of {row['BMI']:.1f} is outside the plausible range")
    return pd.DataFrame([row], columns=MODEL_FEATURES)
