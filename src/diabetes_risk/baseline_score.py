"""A pen-and-paper points score, used as the benchmark the model has to beat.

It follows the structure of the American Diabetes Association risk test
(Bang et al., Ann Intern Med 2009): points for age, sex, high blood pressure,
physical inactivity and BMI category. Two items of the original test, family
history of diabetes and gestational diabetes, are not in this dataset and are
left out, so the maximum here is 9 rather than 11 and the ADA cut-off of 5 is
not directly comparable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def points_score(df: pd.DataFrame) -> pd.Series:
    """Return the 0-9 points score for each row."""
    # Age-band codes: 1-4 are under 40, 5-6 are 40-49, 7-8 are 50-59, 9+ are 60+.
    age_points = np.select([df["Age"] <= 4, df["Age"] <= 6, df["Age"] <= 8], [0, 1, 2], default=3)
    bmi_points = np.select([df["BMI"] < 25, df["BMI"] < 30, df["BMI"] < 40], [0, 1, 2], default=3)
    score = (
        age_points
        + bmi_points
        + (df["Sex"] == 1).astype(int)
        + (df["HighBP"] == 1).astype(int)
        + (df["PhysActivity"] == 0).astype(int)
    )
    return pd.Series(score, index=df.index, name="points_score")
