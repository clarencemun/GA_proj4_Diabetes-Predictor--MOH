"""Static figures for the model report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _pct(ax, axis: str = "both") -> None:
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)


def roc_figure(y, curves: dict[str, np.ndarray], aucs: dict[str, float], point, path: Path):
    """ROC curves for up to three scores, with the chosen operating point marked."""
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, zorder=1)
    for (name, score), color in zip(curves.items(), [BLUE, ORANGE, AQUA], strict=False):
        fpr, tpr, _ = roc_curve(y, score)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC {aucs[name]:.3f})")
    x, y_pt = 1 - point["specificity"], point["sensitivity"]
    ax.scatter([x], [y_pt], s=70, color=BLUE, edgecolor="white", linewidth=2, zorder=5)
    ax.annotate(
        f"Screening threshold\n{y_pt:.0%} sensitivity, {point['specificity']:.0%} specificity",
        (x, y_pt),
        xytext=(18, -34),
        textcoords="offset points",
        color=TEXT,
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
    )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.005),
        xlabel="False positive rate (1 - specificity)",
        ylabel="Sensitivity",
        title="Discrimination on the held-out test set",
    )
    _pct(ax)
    ax.legend(loc="lower right")
    _save(fig, path)


def calibration_figure(bins: list[dict[str, float]], path: Path):
    """Predicted vs observed diabetes rate by tenth of predicted risk."""
    pred = np.array([b["predicted"] for b in bins])
    obs = np.array([b["observed"] for b in bins])
    top = max(pred.max(), obs.max()) * 1.08
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, top], [0, top], color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(top * 0.80, top * 0.86, "perfect calibration", color=MUTED, fontsize=9, rotation=43, ha="center", va="center")
    ax.plot(pred, obs, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5)
    ax.set(
        xlim=(0, top),
        ylim=(0, top),
        xlabel="Mean predicted probability",
        ylabel="Observed share with diabetes",
        title="Calibration: tenths of predicted risk, test set",
    )
    _pct(ax)
    _save(fig, path)


def threshold_figure(thresholds, sens, spec, ppv, chosen: float, path: Path):
    """How sensitivity, specificity and PPV trade off as the threshold moves."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for values, color, name in [
        (sens, BLUE, "Sensitivity"),
        (spec, ORANGE, "Specificity"),
        (ppv, AQUA, "Precision (PPV)"),
    ]:
        ax.plot(thresholds, values, color=color, lw=2, label=name)
    ax.axvline(chosen, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(chosen + 0.008, 0.97, f"chosen threshold {chosen:.0%}", color=TEXT, fontsize=9, va="top")
    ax.set(
        xlim=(0, 0.6),
        ylim=(0, 1.005),
        xlabel="Flag everyone whose predicted probability is at least...",
        title="What moving the threshold buys and costs (test set)",
    )
    _pct(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    _save(fig, path)


def prevalence_figure(sens: float, spec: float, marks: dict[str, float], path: Path):
    """Precision as a function of prevalence, with sensitivity and specificity fixed."""
    from .metrics import ppv_at_prevalence

    prev = np.linspace(0.005, 0.6, 300)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(prev, ppv_at_prevalence(sens, spec, prev), color=BLUE, lw=2)
    for label, p in marks.items():
        v = float(ppv_at_prevalence(sens, spec, p))
        ax.scatter([p], [v], s=70, color=BLUE, edgecolor="white", linewidth=2, zorder=5)
        ax.annotate(f"{label}\nprecision {v:.0%}", (p, v), xytext=(10, -30), textcoords="offset points", color=TEXT, fontsize=9)
    ax.set(
        xlim=(0, 0.6),
        ylim=(0, 1.005),
        xlabel="Share of the screened population that has diabetes",
        ylabel="Precision (PPV)",
        title=f"Same model, different precision ({sens:.0%} sensitivity, {spec:.0%} specificity)",
    )
    _pct(ax)
    _save(fig, path)


def subgroup_figure(rows: list[dict], path: Path):
    """Sensitivity and specificity at the screening threshold, by subgroup."""
    labels = [f"{r['group']}: {r['level']}".replace("$", r"\$") for r in rows]
    ypos = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(rows) + 1.4))
    for r, y in zip(rows, ypos, strict=True):
        ax.plot([r["sensitivity"], r["specificity"]], [y, y], color=GRID, lw=2, zorder=1)
    ax.scatter(
        [r["sensitivity"] for r in rows], ypos, s=64, color=BLUE, edgecolor="white", linewidth=1.5, label="Sensitivity", zorder=3
    )
    ax.scatter(
        [r["specificity"] for r in rows],
        ypos,
        s=64,
        color=ORANGE,
        marker="s",
        edgecolor="white",
        linewidth=1.5,
        label="Specificity",
        zorder=3,
    )
    ax.set_yticks(ypos, labels)
    ax.tick_params(axis="y", labelcolor=TEXT)
    ax.set(xlim=(0, 1), title="One threshold does not treat every group alike (test set)")
    ax.grid(axis="y", visible=False)
    _pct(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    _save(fig, path)
