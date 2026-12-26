"""Model definitions, the saved-model bundle, and per-person explanations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler

from .data import REPO_ROOT, SEED
from .features import BMI_MAX, BMI_MIN, FEATURE_LABELS, MODEL_FEATURES

MODEL_PATH = REPO_ROOT / "models" / "diabetes_risk_model.joblib"

_CATEGORICAL = ["Age", "GenHlth", "Education", "Income"]
_SCALED = ["MentHlth", "PhysHlth"]


def _clip_bmi(x):
    return np.clip(x, BMI_MIN, BMI_MAX)


def make_logistic(features: list[str]) -> Pipeline:
    """Logistic regression with a smooth BMI curve and one level per age band.

    Additive on the log-odds scale, so each answer's effect on the score can
    be read off directly.
    """
    categorical = [f for f in features if f in _CATEGORICAL]
    scaled = [f for f in features if f in _SCALED]
    passthrough = [f for f in features if f not in {*categorical, *scaled, "BMI"}]
    bmi_curve = Pipeline(
        [
            ("clip", FunctionTransformer(_clip_bmi, feature_names_out="one-to-one")),
            ("spline", SplineTransformer(n_knots=6, degree=3, include_bias=False)),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("bmi", bmi_curve, ["BMI"]),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical),
            ("days", StandardScaler(), scaled),
            ("binary", "passthrough", passthrough),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("classifier", LogisticRegression(max_iter=2000))])


def make_boosting(features: list[str]) -> Pipeline:
    """Gradient-boosted trees: the flexible model the logistic one is compared with."""
    del features  # trees take the raw columns as they are
    return Pipeline(
        [
            (
                "classifier",
                HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, early_stopping=True, random_state=SEED),
            )
        ]
    )


@dataclass
class RiskModel:
    """A fitted pipeline plus everything needed to use it responsibly."""

    pipeline: Pipeline
    features: list[str]
    threshold: float
    reference: dict[str, float]  # a typical respondent, used for explanations
    meta: dict[str, Any]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Estimated probability of diabetes for each row."""
        return self.pipeline.predict_proba(X[self.features])[:, 1]

    def flag(self, X: pd.DataFrame) -> np.ndarray:
        """True where the estimate is at or above the screening threshold."""
        return self.predict_proba(X) >= self.threshold

    def explain(self, row: pd.DataFrame) -> pd.DataFrame:
        """How much each answer moves this person's estimate, in log-odds.

        Each answer is swapped, one at a time, for the typical respondent's
        answer; the change in log-odds is that answer's contribution. For the
        logistic model, which is additive, this is exact.
        """
        if len(row) != 1:
            raise ValueError("explain() takes exactly one row")
        row = row[self.features].reset_index(drop=True)
        variants = pd.concat([row] * (len(self.features) + 1), ignore_index=True)
        for i, feature in enumerate(self.features, start=1):
            variants.loc[i, feature] = self.reference[feature]
        prob = np.clip(self.predict_proba(variants), 1e-9, 1 - 1e-9)
        log_odds = np.log(prob / (1 - prob))
        out = pd.DataFrame(
            {
                "feature": self.features,
                "label": [FEATURE_LABELS[f] for f in self.features],
                "value": row.iloc[0].to_numpy(),
                "reference": [self.reference[f] for f in self.features],
                "contribution": log_odds[0] - log_odds[1:],
            }
        )
        return out.sort_values("contribution", key=np.abs, ascending=False, ignore_index=True)

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path = MODEL_PATH) -> RiskModel:
        model = joblib.load(path)
        if not isinstance(model, RiskModel):
            raise TypeError(f"{path} does not contain a RiskModel")
        return model


def reference_profile(train: pd.DataFrame) -> dict[str, float]:
    """The median answer to each question: a 'typical respondent'."""
    return {f: float(train[f].median()) for f in MODEL_FEATURES}
