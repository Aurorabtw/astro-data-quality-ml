"""Figure: per-condition detection rate next to the false-alarm rate on original data."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"SVM": "#257de0", "1D CNN": "#f47230", "Random forest": "#00b894"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_results(per_cond: pd.DataFrame, per_seed: pd.DataFrame, models: list[str],
                 family_labels: dict[str, str], path: Path) -> None:
    conditions = per_cond[["family", "severity"]].drop_duplicates().to_records(index=False).tolist()
    stats = per_cond.groupby(["model", "family", "severity"])["detection_rate"].agg(["mean", "std"])
    fpr = per_seed.groupby("model")["false_alarm_rate"].agg(["mean", "std"])

    fig, (ax, ax_fa) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True,
                                    gridspec_kw={"width_ratios": [5, 1], "wspace": 0.06})
    width = 0.8 / len(models)
    gap = 0.6  # extra space between fault families
    x = np.array([i + gap * (i // 3) for i in range(len(conditions))], dtype=float)
    for k, model in enumerate(models):
        means = [stats.loc[(model, f, s), "mean"] for f, s in conditions]
        stds = np.nan_to_num([stats.loc[(model, f, s), "std"] for f, s in conditions])
        ax.bar(x + (k - 1) * width, means, width * 0.92, yerr=stds, color=COLORS[model], label=model,
               error_kw={"elinewidth": 0.8, "ecolor": MUTED, "capsize": 0})
        ax_fa.bar(k * width, fpr.loc[model, "mean"], width * 0.92, yerr=np.nan_to_num(fpr.loc[model, "std"]),
                  color=COLORS[model], error_kw={"elinewidth": 0.8, "ecolor": MUTED, "capsize": 0})
        ax_fa.text(k * width, fpr.loc[model, "mean"] + 0.03, f"{fpr.loc[model, 'mean']:.2f}",
                   ha="center", va="bottom", fontsize=8, color=TEXT)

    ax.set_xticks(x, [f"s={s:.1f}" for _, s in conditions], fontsize=8)
    for i in range(0, len(conditions), 3):
        family = conditions[i][0]
        ax.text(x[i + 1], -0.16, family_labels[family], ha="center", va="top", fontsize=9, color=TEXT,
                transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Fraction of test windows flagged", color=TEXT)
    ax.set_title("Detection rate per fault condition (corrupted copies)", loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, ncol=len(models), loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=9)
    _style(ax)

    ax_fa.set_xticks([k * width for k in range(len(models))], models, rotation=30, ha="right", fontsize=8)
    ax_fa.set_title("False alarms\non original data", loc="left", fontsize=11, color=TEXT)
    _style(ax_fa)

    fig.text(0.01, 0.005, "Mean over model seeds; error bars = std. Test stars are unseen during training; "
             "thresholds fixed on validation stars.", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.22)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
