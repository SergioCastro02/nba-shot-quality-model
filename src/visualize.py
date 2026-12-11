"""
Court visualizations: shot chart, predicted FG% heatmap, feature importance.

NBA API coordinate system (tenths of feet):
  - Basket at (0, 0)
  - Positive Y → toward half-court
  - X range [-250, 250] (50 ft wide)
  - Y range [-47.5, 422.5] (half-court depth)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns

from config import OUTPUTS_DIR

_COURT_BG = "#1a1a2e"
_LINE = "#d0d0d0"


# ---------------------------------------------------------------------------
# Court drawing
# ---------------------------------------------------------------------------

def _draw_court(ax, color=_LINE, lw=1.5):
    # Basket ring
    ax.add_patch(plt.Circle((0, 0), 7.5, color=color, fill=False, lw=lw, zorder=3))
    ax.plot(0, 0, "o", color=color, ms=3, zorder=3)

    # Backboard
    ax.plot([-30, 30], [-7.5, -7.5], color=color, lw=lw, zorder=3)

    # Paint (key)
    ax.add_patch(
        patches.Rectangle((-80, -47.5), 160, 190, color=color, fill=False, lw=lw, zorder=3)
    )

    # Free-throw circle (solid top, dashed bottom)
    ax.add_patch(
        patches.Arc((0, 142.5), 120, 120, theta1=0, theta2=180, color=color, lw=lw, zorder=3)
    )
    ax.add_patch(
        patches.Arc(
            (0, 142.5), 120, 120, theta1=180, theta2=360,
            color=color, lw=lw, linestyle="dashed", zorder=3
        )
    )

    # 3-point arc + corner straights
    ax.add_patch(
        patches.Arc((0, 0), 475, 475, theta1=22, theta2=158, color=color, lw=lw, zorder=3)
    )
    ax.plot([-220, -220], [-47.5, 92.5], color=color, lw=lw, zorder=3)
    ax.plot([220, 220], [-47.5, 92.5], color=color, lw=lw, zorder=3)

    # Restricted area arc
    ax.add_patch(
        patches.Arc((0, 0), 80, 80, theta1=0, theta2=180, color=color, lw=lw, zorder=3)
    )

    # Half-court line
    ax.plot([-250, 250], [422.5, 422.5], color=color, lw=lw, zorder=3)


def _court_axes(figsize=(10, 9)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=_COURT_BG)
    ax.set_facecolor(_COURT_BG)
    ax.set_xlim(-250, 250)
    ax.set_ylim(-47.5, 422.5)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def shot_chart(df: pd.DataFrame, title: str = "NBA Shot Chart") -> None:
    """Scatter plot of all shots on a half-court (green = made, red = missed)."""
    made = df[df["SHOT_MADE_FLAG"] == 1]
    missed = df[df["SHOT_MADE_FLAG"] == 0]

    fig, ax = _court_axes()
    ax.scatter(missed["LOC_X"], missed["LOC_Y"], c="#e74c3c", alpha=0.25, s=6, label="Missed")
    ax.scatter(made["LOC_X"], made["LOC_Y"], c="#2ecc71", alpha=0.35, s=6, label="Made")
    _draw_court(ax)
    ax.legend(
        loc="upper right", facecolor=_COURT_BG, labelcolor="white",
        fontsize=9, markerscale=2.5,
    )
    ax.set_title(title, color="white", fontsize=13, pad=10)
    fig.tight_layout()
    _save(fig, "shot_chart.png")


def shot_probability_heatmap(coords_df: pd.DataFrame, y_pred_proba: np.ndarray) -> None:
    """Hexbin heatmap of mean predicted FG% at each court location."""
    plot_df = coords_df[["LOC_X", "LOC_Y"]].copy()
    plot_df["PRED"] = y_pred_proba

    fig, ax = _court_axes()
    hb = ax.hexbin(
        plot_df["LOC_X"], plot_df["LOC_Y"],
        C=plot_df["PRED"],
        gridsize=40,
        cmap="RdYlGn",
        reduce_C_function=np.mean,
        extent=(-250, 250, -47.5, 422.5),
        alpha=0.85,
        zorder=2,
    )
    _draw_court(ax, color="white", lw=1.2)

    cb = fig.colorbar(hb, ax=ax, pad=0.02, fraction=0.035)
    cb.set_label("Predicted FG%", color="white", fontsize=10)
    cb.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")

    ax.set_title("Shot Quality Heatmap — Predicted FG%", color="white", fontsize=13, pad=10)
    fig.tight_layout()
    _save(fig, "shot_quality_heatmap.png")


def feature_importance_plot(model, feature_names: list) -> None:
    """Horizontal bar chart of XGBoost gain-based feature importances."""
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [feature_names[i] for i in idx]
    sns.barplot(
        x=importances[idx],
        y=labels,
        hue=labels,
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title("Feature Importance — XGBoost (Gain)")
    ax.set_xlabel("Importance Score")
    fig.tight_layout()
    _save(fig, "feature_importance.png")


def _save(fig, filename: str) -> None:
    path = OUTPUTS_DIR / filename
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")
