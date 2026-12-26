"""Train, select, evaluate and save the screening model.

    python -m diabetes_risk.train

Writes the fitted model to `models/`, the numbers to `reports/metrics.json`,
the figures to `reports/figures/` and a readable summary to
`reports/model_report.md`.
"""

from __future__ import annotations

import json
import platform
from datetime import date

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score

from . import __version__, plots
from .baseline_score import points_score
from .data import REPO_ROOT, SEED, load_data, split_data
from .features import AGE_BANDS, ALL_FEATURES, MODEL_FEATURES, TARGET
from .metrics import (
    bootstrap_ci,
    calibration,
    calibration_bins,
    discrimination,
    operating_point,
    threshold_for_sensitivity,
)
from .model import RiskModel, make_boosting, make_logistic, reference_profile

REPORTS = REPO_ROOT / "reports"
FIGURES = REPORTS / "figures"

# Decided before looking at any results.
TARGET_SENSITIVITY = 0.80  # a screening tool should catch 4 in 5 cases
SIMPLICITY_MARGIN = 0.01  # boosting must beat logistic by this much AUC to be chosen

SUBGROUPS = {
    "Age": lambda d: pd.cut(d["Age"], [0, 5, 9, 13], labels=["18-44", "45-64", "65+"]),
    "Sex": lambda d: d["Sex"].map({0.0: "Female", 1.0: "Male"}),
    "Income": lambda d: pd.cut(d["Income"], [0, 5, 7, 8], labels=["under $35k", "$35k-$75k", "$75k and over"]),
    "Education": lambda d: pd.cut(
        d["Education"], [0, 4, 5, 6], labels=["High school or less", "Some college", "College graduate"]
    ),
}


def _subgroup_rows(test: pd.DataFrame, prob: np.ndarray, threshold: float) -> list[dict]:
    rows = []
    y = test[TARGET].to_numpy()
    for group, assign in SUBGROUPS.items():
        levels = assign(test)
        for level in levels.cat.categories if hasattr(levels, "cat") else sorted(levels.unique()):
            mask = (levels == level).to_numpy()
            point = operating_point(y[mask], prob[mask], threshold)
            rows.append(
                {
                    "group": group,
                    "level": str(level),
                    "n": int(mask.sum()),
                    "prevalence": float(y[mask].mean()),
                    "roc_auc": float(roc_auc_score(y[mask], prob[mask])),
                    "sensitivity": point["sensitivity"],
                    "specificity": point["specificity"],
                    "ppv": point["ppv"],
                    "flagged_fraction": point["flagged_fraction"],
                }
            )
    return rows


def run() -> dict:
    df = load_data()
    splits = split_data(df)
    train, val, test = splits.train, splits.val, splits.test
    y_train, y_val, y_test = train[TARGET], val[TARGET], test[TARGET]

    # --- Fit candidates on train, compare on validation ---------------------
    candidates = {
        "logistic": (make_logistic, MODEL_FEATURES),
        "boosting": (make_boosting, MODEL_FEATURES),
        "logistic_all_features": (make_logistic, ALL_FEATURES),
        "boosting_all_features": (make_boosting, ALL_FEATURES),
    }
    fitted, validation = {}, {}
    for name, (factory, features) in candidates.items():
        pipeline = factory(features).fit(train[features], y_train)
        fitted[name] = (pipeline, features)
        prob = pipeline.predict_proba(val[features])[:, 1]
        validation[name] = {**discrimination(y_val, prob), "brier": calibration(y_val, prob)["brier"]}
        print(f"validation  {name:24s} AUC {validation[name]['roc_auc']:.4f}")
    validation["points_score"] = discrimination(y_val, points_score(val))

    gain = validation["boosting"]["roc_auc"] - validation["logistic"]["roc_auc"]
    chosen = "boosting" if gain >= SIMPLICITY_MARGIN else "logistic"
    pipeline, features = fitted[chosen]

    # --- Threshold on validation -------------------------------------------
    val_prob = pipeline.predict_proba(val[features])[:, 1]
    threshold = threshold_for_sensitivity(y_val, val_prob, TARGET_SENSITIVITY)

    # --- Test set: touched once, here ---------------------------------------
    test_prob = pipeline.predict_proba(test[features])[:, 1]
    other = "boosting" if chosen == "logistic" else "logistic"
    other_prob = fitted[other][0].predict_proba(test[fitted[other][1]])[:, 1]
    score_test = points_score(test)

    point = operating_point(y_test, test_prob, threshold)
    # The points score at the cut-off that gets closest to the same sensitivity.
    score_cut = min(
        range(1, 10),
        key=lambda c: abs(operating_point(y_test, score_test, c)["sensitivity"] - point["sensitivity"]),
    )
    test_metrics = {
        "n": int(len(test)),
        "prevalence": float(y_test.mean()),
        **discrimination(y_test, test_prob),
        "roc_auc_ci": bootstrap_ci(y_test, test_prob, roc_auc_score),
        "calibration": calibration(y_test, test_prob),
        "calibration_bins": calibration_bins(y_test, test_prob),
        "operating_point": point,
        "sensitivity_ci": bootstrap_ci(y_test, test_prob, lambda y, s: operating_point(y, s, threshold)["sensitivity"]),
        "specificity_ci": bootstrap_ci(y_test, test_prob, lambda y, s: operating_point(y, s, threshold)["specificity"]),
        "comparison": {
            other: discrimination(y_test, other_prob),
            "points_score": {
                **discrimination(y_test, score_test),
                "cutoff": score_cut,
                "operating_point": operating_point(y_test, score_test, score_cut),
            },
        },
        "subgroups": _subgroup_rows(test, test_prob, threshold),
    }

    meta = {
        "package_version": __version__,
        "trained_on": date.today().isoformat(),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "seed": SEED,
        "data": "CDC BRFSS 2015 (Kaggle extract by Alex Teboul), 253,680 US adults",
        "rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "chosen_model": chosen,
        "selection_rule": (f"logistic regression unless boosting improves validation ROC-AUC by >= {SIMPLICITY_MARGIN}"),
        "boosting_auc_gain_on_validation": float(gain),
        "target_sensitivity": TARGET_SENSITIVITY,
        "threshold": threshold,
        "features": features,
    }
    # The handful of test-set numbers the app quotes to users.
    meta["test_summary"] = {
        "prevalence": test_metrics["prevalence"],
        "roc_auc": test_metrics["roc_auc"],
        "sensitivity": point["sensitivity"],
        "specificity": point["specificity"],
        "ppv": point["ppv"],
    }
    model = RiskModel(pipeline, features, threshold, reference_profile(train), meta)
    model.save()

    metrics = {"meta": meta, "validation": validation, "test": test_metrics}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # --- Figures -------------------------------------------------------------
    names = {"logistic": "Logistic regression", "boosting": "Gradient boosting"}
    curves = {names[chosen]: test_prob, names[other]: other_prob, "Points score": score_test}
    aucs = {
        names[chosen]: test_metrics["roc_auc"],
        names[other]: test_metrics["comparison"][other]["roc_auc"],
        "Points score": test_metrics["comparison"]["points_score"]["roc_auc"],
    }
    plots.roc_figure(y_test, curves, aucs, point, FIGURES / "roc.png")
    plots.calibration_figure(test_metrics["calibration_bins"], FIGURES / "calibration.png")
    grid = np.linspace(0.01, 0.6, 120)
    sweep = [operating_point(y_test, test_prob, t) for t in grid]
    plots.threshold_figure(
        grid,
        [s["sensitivity"] for s in sweep],
        [s["specificity"] for s in sweep],
        [s["ppv"] for s in sweep],
        threshold,
        FIGURES / "threshold.png",
    )
    plots.prevalence_figure(
        point["sensitivity"],
        point["specificity"],
        {"Survey population (14%)": float(y_test.mean()), "Balanced 50/50 sample": 0.5},
        FIGURES / "prevalence.png",
    )
    plots.subgroup_figure(test_metrics["subgroups"], FIGURES / "subgroups.png")

    (REPORTS / "model_report.md").write_text(render_report(metrics, model))
    return metrics


def render_report(metrics: dict, model: RiskModel) -> str:
    meta, val, test = metrics["meta"], metrics["validation"], metrics["test"]
    point, cal = test["operating_point"], test["calibration"]
    score = test["comparison"]["points_score"]
    other = next(k for k in test["comparison"] if k != "points_score")
    names = {
        "logistic": "Logistic regression",
        "boosting": "Gradient boosting",
        "logistic_all_features": "Logistic regression, all 21 features",
        "boosting_all_features": "Gradient boosting, all 21 features",
        "points_score": "Points score (benchmark)",
    }
    ref = model.reference
    lines = [
        "# Model report",
        "",
        f"Generated by `python -m diabetes_risk.train` on {meta['trained_on']} "
        f"(scikit-learn {meta['scikit_learn']}, seed {meta['seed']}). Do not edit by hand.",
        "",
        "## Data and splits",
        "",
        f"{meta['data']}. Stratified split: {meta['rows']['train']:,} train, "
        f"{meta['rows']['validation']:,} validation, {meta['rows']['test']:,} test. "
        f"{test['prevalence']:.1%} of respondents have been told by a doctor that they have diabetes. "
        "Respondents with prediabetes only are counted as not diabetic (checked against the three-class file).",
        "",
        "## Model selection (validation set)",
        "",
        "| Model | ROC-AUC | PR-AUC | Brier |",
        "|---|---|---|---|",
    ]
    for key, label in names.items():
        v = val[key]
        brier = f"{v['brier']:.4f}" if "brier" in v else "n/a"
        mark = " **(chosen)**" if key == meta["chosen_model"] else ""
        lines.append(f"| {label}{mark} | {v['roc_auc']:.3f} | {v['pr_auc']:.3f} | {brier} |")
    lines += [
        "",
        f"Rule, fixed in advance: {meta['selection_rule']}. Boosting gained "
        f"{meta['boosting_auc_gain_on_validation']:+.4f}, so the chosen model is "
        f"**{names[meta['chosen_model']].lower()}**.",
        "",
        "The two 'all 21 features' rows add income, education and three healthcare-access "
        "variables. They are shown to make the cost of leaving those out visible; they were "
        "never candidates for deployment.",
        "",
        "## Test-set performance",
        "",
        f"The threshold ({meta['threshold']:.3f}) was set on the validation set to catch "
        f"{meta['target_sensitivity']:.0%} of cases, then applied unchanged to the test set.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| ROC-AUC | {test['roc_auc']:.3f} (95% CI {test['roc_auc_ci'][0]:.3f}-{test['roc_auc_ci'][1]:.3f}) |",
        f"| PR-AUC | {test['pr_auc']:.3f} (chance level {test['prevalence']:.3f}) |",
        f"| Sensitivity | {point['sensitivity']:.1%} (95% CI {test['sensitivity_ci'][0]:.1%}-{test['sensitivity_ci'][1]:.1%}) |",
        f"| Specificity | {point['specificity']:.1%} (95% CI {test['specificity_ci'][0]:.1%}-{test['specificity_ci'][1]:.1%}) |",
        f"| Precision (PPV) | {point['ppv']:.1%} |",
        f"| Negative predictive value | {point['npv']:.1%} |",
        f"| Share of people flagged | {point['flagged_fraction']:.1%} |",
        f"| Brier score | {cal['brier']:.4f} |",
        f"| Mean predicted vs observed rate | {cal['mean_predicted']:.1%} vs {cal['observed_rate']:.1%} |",
        f"| Calibration slope / intercept | {cal['slope']:.2f} / {cal['intercept']:+.2f} |",
        "",
        f"Confusion matrix at the threshold: {point['tp']:,} true positives, {point['fn']:,} false "
        f"negatives, {point['fp']:,} false positives, {point['tn']:,} true negatives.",
        "",
        "![ROC curves](figures/roc.png)",
        "",
        "### Against the alternatives",
        "",
        "| Score | ROC-AUC | PR-AUC |",
        "|---|---|---|",
        f"| {names[meta['chosen_model']]} (chosen) | {test['roc_auc']:.3f} | {test['pr_auc']:.3f} |",
        f"| {names[other]} | {test['comparison'][other]['roc_auc']:.3f} | {test['comparison'][other]['pr_auc']:.3f} |",
        f"| Points score | {score['roc_auc']:.3f} | {score['pr_auc']:.3f} |",
        "",
        f"The points score flags people at {score['cutoff']} points or more to get closest to the same "
        f"sensitivity: {score['operating_point']['sensitivity']:.1%} sensitivity at "
        f"{score['operating_point']['specificity']:.1%} specificity, flagging "
        f"{score['operating_point']['flagged_fraction']:.1%} of people.",
        "",
        "## Calibration",
        "",
        "![Calibration](figures/calibration.png)",
        "",
        "## Choosing the threshold",
        "",
        "![Threshold trade-off](figures/threshold.png)",
        "",
        "## Precision depends on who is screened",
        "",
        "![Precision vs prevalence](figures/prevalence.png)",
        "",
        "## Subgroups",
        "",
        "Income and education are not model inputs; they are used here only to audit the model.",
        "",
        "| Group | Level | n | Prevalence | ROC-AUC | Sensitivity | Specificity | PPV | Flagged |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in test["subgroups"]:
        lines.append(
            f"| {r['group']} | {r['level']} | {r['n']:,} | {r['prevalence']:.1%} | {r['roc_auc']:.3f} "
            f"| {r['sensitivity']:.1%} | {r['specificity']:.1%} | {r['ppv']:.1%} | {r['flagged_fraction']:.1%} |"
        )
    lines += [
        "",
        "![Subgroups](figures/subgroups.png)",
        "",
        "## Reference profile",
        "",
        "Explanations in the app compare a person's answers with the median training respondent: "
        f"age {AGE_BANDS[int(ref['Age'])]}, BMI {ref['BMI']:.0f}, general health rated "
        f"{int(ref['GenHlth'])} of 5, with the most common answer to each yes/no question.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    run()
