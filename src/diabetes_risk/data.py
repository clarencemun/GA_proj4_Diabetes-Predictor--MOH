"""Loading and splitting the survey data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .features import ALL_FEATURES, TARGET

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "diabetes_binary_health_indicators_BRFSS2015.csv"
SEED = 42


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the full survey extract (253,680 respondents, ~14% diabetic).

    About 24,000 rows are exact duplicates of another row. They are kept: the
    file has no respondent ID, the answers are coarse (mostly yes/no), and
    healthy respondents legitimately give identical answers. Dropping them
    would remove real people and understate how common those profiles are.
    """
    df = pd.read_csv(path)
    return df[[TARGET, *ALL_FEATURES]].astype(float)


def split_data(df: pd.DataFrame, seed: int = SEED) -> Splits:
    """Stratified 60/20/20 split into train, validation and test.

    Train fits the models. Validation picks the model and the decision
    threshold. Test is used once, for the reported numbers.
    """
    train_val, test = train_test_split(df, test_size=0.20, stratify=df[TARGET], random_state=seed)
    train, val = train_test_split(train_val, test_size=0.25, stratify=train_val[TARGET], random_state=seed)
    return Splits(train=train, val=val, test=test)
