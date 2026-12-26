"""Evaluation metrics for a screening model."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def operating_point(y_true, score, threshold: float) -> dict[str, float]:
    """Screening metrics when everyone scoring at or above `threshold` is flagged."""
    y = np.asarray(y_true).astype(bool)
    flagged = np.asarray(score) >= threshold
    tp = int((flagged & y).sum())
    fp = int((flagged & ~y).sum())
    fn = int((~flagged & y).sum())
    tn = int((~flagged & ~y).sum())
    return {
        "threshold": float(threshold),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "ppv": tp / (tp + fp) if tp + fp else float("nan"),
        "npv": tn / (tn + fn) if tn + fn else float("nan"),
        "flagged_fraction": float(flagged.mean()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def threshold_for_sensitivity(y_true, score, target: float) -> float:
    """Highest threshold that still catches at least `target` of the true cases."""
    positives = np.sort(np.asarray(score)[np.asarray(y_true).astype(bool)])
    # Flagging score >= positives[k] catches len - k cases.
    k = int(np.floor(len(positives) * (1 - target)))
    return float(positives[k])


def discrimination(y_true, score) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, score)),
        "pr_auc": float(average_precision_score(y_true, score)),
    }


def calibration(y_true, prob) -> dict[str, float]:
    """Brier score plus calibration slope and intercept (ideal: 1 and 0)."""
    y = np.asarray(y_true, dtype=float)
    prob = np.clip(np.asarray(prob), 1e-6, 1 - 1e-6)
    design = np.column_stack([np.ones_like(prob), np.log(prob / (1 - prob))])
    beta = np.array([0.0, 1.0])
    for _ in range(25):  # Newton's method for an unpenalised logistic fit
        fitted = 1 / (1 + np.exp(-design @ beta))
        hessian = design.T @ (design * (fitted * (1 - fitted))[:, None])
        beta = beta + np.linalg.solve(hessian, design.T @ (y - fitted))
    return {
        "brier": float(brier_score_loss(y, prob)),
        "mean_predicted": float(prob.mean()),
        "observed_rate": float(y.mean()),
        "slope": float(beta[1]),
        "intercept": float(beta[0]),
    }


def calibration_bins(y_true, prob, n_bins: int = 10) -> list[dict[str, float]]:
    """Mean predicted vs observed rate in equal-sized bins of predicted risk."""
    y = np.asarray(y_true)
    prob = np.asarray(prob)
    order = np.argsort(prob)
    return [{"predicted": float(prob[idx].mean()), "observed": float(y[idx].mean())} for idx in np.array_split(order, n_bins)]


def bootstrap_ci(y_true, score, fn, n_boot: int = 300, seed: int = 0) -> list[float]:
    """95% percentile bootstrap interval for `fn(y, score)`."""
    y = np.asarray(y_true)
    score = np.asarray(score)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        stats.append(fn(y[idx], score[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [float(lo), float(hi)]


def ppv_at_prevalence(sensitivity: float, specificity: float, prevalence):
    """Positive predictive value implied by Bayes' rule at a given prevalence."""
    prevalence = np.asarray(prevalence, dtype=float)
    true_pos = sensitivity * prevalence
    false_pos = (1 - specificity) * (1 - prevalence)
    return true_pos / (true_pos + false_pos)
