import matplotlib.pyplot as plt
import numpy as np


def plot_forecast_vs_actual(actual, forecast, residual, flags, threshold, title, save_path=None):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(actual, label="actual", color="#2563eb", linewidth=1.2)
    axes[0].plot(forecast, label="forecast", color="#f97316", linewidth=1.2, linestyle="--")
    axes[0].set_title(f"{title} - Forecast vs Actual")
    axes[0].legend()

    axes[1].plot(residual, color="#64748b", linewidth=1.0, label="residual")
    axes[1].axhline(threshold, color="#dc2626", linestyle="--", label="anomaly threshold")
    flagged_idx = np.where(flags == 1)[0]
    axes[1].scatter(flagged_idx, residual[flagged_idx], color="#dc2626", s=15, zorder=5, label="flagged anomaly")
    axes[1].set_title("Forecast Deviation and Anomaly Flags")
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig


def plot_model_comparison(results_df, title, save_path=None):
    fig, ax = plt.subplots(figsize=(9, 5))
    results_df[["precision", "recall", "f1", "mcc"]].plot(kind="bar", ax=ax)
    ax.set_title(title)
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig


def plot_cross_domain_heatmap(comparison_df, save_path=None):
    import matplotlib.colors as mcolors

    fig, ax = plt.subplots(figsize=(8, 6))
    pivot = comparison_df.reset_index()
    pivot.columns = ["domain", "model", "precision", "recall", "f1", "mcc"]
    heat = pivot.pivot(index="model", columns="domain", values="f1")
    im = ax.imshow(heat.values, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(heat.columns)))
    ax.set_xticklabels(heat.columns)
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels(heat.index)
    for i in range(len(heat.index)):
        for j in range(len(heat.columns)):
            ax.text(j, i, f"{heat.values[i, j]:.2f}", ha="center", va="center", color="white")
    ax.set_title("F1 Score by Model and Domain")
    fig.colorbar(im, ax=ax, label="F1 score")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig
