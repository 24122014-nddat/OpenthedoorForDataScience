"""Shared publication-ready Matplotlib/Seaborn helpers for CSC17104 Final Project."""

from typing import Iterable, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROLE_ORDER = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "SUPPORT"]
ROLE_COLORS = {
    "TOP": "#d95f02",
    "JUNGLE": "#1b9e77",
    "MIDDLE": "#7570b3",
    "BOTTOM": "#e7298a",
    "SUPPORT": "#66a61e",
}
TIER_ORDER = [
    "IRON",
    "BRONZE",
    "SILVER",
    "GOLD",
    "PLATINUM",
    "EMERALD",
    "DIAMOND",
    "MASTER",
    "GRANDMASTER",
    "CHALLENGER",
]


def set_project_style() -> None:
    """Apply consistent theme, font sizes, and grid styling across all notebooks."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 115,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_forest_odds_ratio(
    df_or: pd.DataFrame,
    label_col: str = "label",
    or_col: str = "odds_ratio",
    low_col: str = "ci_low",
    high_col: str = "ci_high",
    group_col: Optional[str] = None,
    title: str = "Odds Ratios (95% Confidence Interval)",
    xlabel: str = "Odds Ratio (OR) cho Đội Xanh thắng (+1 đơn vị chênh lệch)",
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot a horizontal Forest plot of Odds Ratios with 95% confidence intervals."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9.5, 5.2))

    data = df_or.copy().reset_index(drop=True)
    y_positions = np.arange(len(data))

    if group_col and group_col in data.columns:
        groups = list(dict.fromkeys(data[group_col]))
        palette = sns.color_palette("Set2", n_colors=len(groups))
        color_map = dict(zip(groups, palette))
        for grp in groups:
            sub = data[data[group_col] == grp]
            ax.errorbar(
                sub[or_col],
                sub.index,
                xerr=[sub[or_col] - sub[low_col], sub[high_col] - sub[or_col]],
                fmt="o",
                capsize=4,
                linewidth=2,
                markersize=7,
                color=color_map[grp],
                label=str(grp),
            )
        ax.legend(title=group_col, frameon=True)
    else:
        ax.errorbar(
            data[or_col],
            y_positions,
            xerr=[data[or_col] - data[low_col], data[high_col] - data[or_col]],
            fmt="o",
            capsize=4,
            linewidth=2,
            markersize=7,
            color="#2b5c8f",
        )

    ax.axvline(1.0, color="#c0392b", linestyle="--", linewidth=1.3, label="Ngưỡng không tác động (OR = 1.0)")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(data[label_col])
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel(xlabel)

    for idx, row in data.iterrows():
        ax.text(
            row[high_col] * 1.02,
            idx,
            f"OR={row[or_col]:.2f} [{row[low_col]:.2f}, {row[high_col]:.2f}]",
            va="center",
            fontsize=8.8,
        )

    ax.set_xlim(left=max(0.5, data[low_col].min() * 0.85), right=data[high_col].max() * 1.32)
    return ax


def plot_dumbbell_comparison(
    df_comp: pd.DataFrame,
    category_col: str,
    col_a: str,
    col_b: str,
    label_a: str,
    label_b: str,
    ref_line: Optional[float] = 20.0,
    title: str = "So sánh tỷ lệ giữa hai phương pháp (%)",
    xlabel: str = "Tỷ lệ (%)",
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot a horizontal dumbbell chart comparing two metrics across categories."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9.5, 4.8))

    data = df_comp.copy().reset_index(drop=True)
    y_pos = np.arange(len(data))

    for i, row in data.iterrows():
        ax.plot([row[col_a], row[col_b]], [i, i], color="#7f8c8d", linewidth=2.4, zorder=1)

    ax.scatter(data[col_a], y_pos, color="#c0392b", s=95, zorder=2, label=label_a)
    ax.scatter(data[col_b], y_pos, color="#1b9e77", s=95, marker="D", zorder=2, label=label_b)

    if ref_line is not None:
        ax.axvline(ref_line, color="#2c3e50", linestyle="--", linewidth=1.2, label=f"Mức cân bằng lý tưởng ({ref_line:.0f}%)")

    for i, row in data.iterrows():
        delta = row[col_b] - row[col_a]
        hi = max(row[col_a], row[col_b])
        ax.text(hi + 0.8, i, f"{row[col_a]:.1f}% → {row[col_b]:.1f}% ({delta:+.1f} đpt)", va="center", fontsize=9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(data[category_col])
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_xlim(0, max(data[col_a].max(), data[col_b].max()) + 13)
    ax.legend(loc="lower right", frameon=True)
    return ax


def annotate_bars_with_ci(
    ax: plt.Axes,
    x_positions: Iterable[float],
    heights: Iterable[float],
    ci_highs: Iterable[float],
    counts: Optional[Iterable[int]] = None,
    pct_scale: float = 100.0,
) -> None:
    """Annotate bar tops with percentage labels and optional sample size n."""
    counts_list = list(counts) if counts is not None else [None] * len(list(x_positions))
    for x, h, hi, n in zip(x_positions, heights, ci_highs, counts_list):
        txt = f"{h * pct_scale:.1f}%"
        if n is not None:
            txt += f"\n(n={n:,})"
        ax.text(x, hi * pct_scale + 1.2, txt, ha="center", va="bottom", fontsize=8.5)
