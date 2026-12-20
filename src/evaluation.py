
"""Reusable regression metrics and diagnostic plots."""

import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.config import (
    OUTPUT_DIR,
    METRICS_PATH,
    TARGET_COLUMNS,
    FEATURE_COLUMNS
)


def calculate_metrics(y_true, y_pred) -> dict:
    """
    Calculate regression metrics independently for heating,
    cooling, and combined outputs.
    """

    results = {}

    # Convert predictions to NumPy arrays
    y_pred = np.asarray(y_pred)

    for index, target in enumerate(TARGET_COLUMNS):

        actual = (
            y_true.iloc[:, index].to_numpy()
            if hasattr(y_true, "iloc")
            else np.asarray(y_true)[:, index]
        )

        predicted = y_pred[:, index]

        results[target] = {
            "MAE": float(
                mean_absolute_error(actual, predicted)
            ),
            "RMSE": float(
                np.sqrt(mean_squared_error(actual, predicted))
            ),
            "R2": float(
                r2_score(actual, predicted)
            )
        }

    # Combined metrics for both prediction targets
    actual_all = (
        y_true.to_numpy()
        if hasattr(y_true, "to_numpy")
        else np.asarray(y_true)
    )

    results["overall"] = {
        "MAE": float(
            mean_absolute_error(actual_all, y_pred)
        ),
        "RMSE": float(
            np.sqrt(mean_squared_error(actual_all, y_pred))
        ),
        "R2_uniform_average": float(
            r2_score(
                actual_all,
                y_pred,
                multioutput="uniform_average"
            )
        )
    }

    return results


def save_metrics(metrics: dict) -> None:
    """Save evaluation metrics as a JSON file."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    METRICS_PATH.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )


def save_diagnostic_plots(
    y_true,
    y_pred,
    feature_importances
) -> None:
    """
    Save actual-vs-predicted, feature importance,
    and residual diagnostic plots.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Convert predictions to NumPy
    y_pred = np.asarray(y_pred)

    actual_values = (
        y_true.to_numpy()
        if hasattr(y_true, "to_numpy")
        else np.asarray(y_true)
    )

    # ------------------------------------------------
    # 1. Actual vs Predicted Plot
    # ------------------------------------------------

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for i, target in enumerate(TARGET_COLUMNS):

        axes[i].scatter(
            actual_values[:, i],
            y_pred[:, i],
            alpha=0.65
        )

        low = min(
            actual_values[:, i].min(),
            y_pred[:, i].min()
        )

        high = max(
            actual_values[:, i].max(),
            y_pred[:, i].max()
        )

        axes[i].plot(
            [low, high],
            [low, high],
            linestyle="--"
        )

        axes[i].set(
            title=target.replace("_", " ").title(),
            xlabel="Actual load",
            ylabel="Predicted load"
        )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "actual_vs_predicted.png",
        dpi=150
    )

    plt.close(fig)

    # ------------------------------------------------
    # 2. Feature Importance Plot
    # ------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    importance_series = pd.Series(
        np.asarray(feature_importances).ravel(),
        index=FEATURE_COLUMNS
    )

    importance_series.sort_values().plot(
        kind="barh",
        ax=ax
    )

    ax.set(
        title="Decision Tree Feature Importance",
        xlabel="Importance",
        ylabel="Features"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "feature_importance.png",
        dpi=150
    )

    plt.close(fig)

    # ------------------------------------------------
    # 3. Residual Plot
    # ------------------------------------------------

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for i, target in enumerate(TARGET_COLUMNS):

        residuals = (
            actual_values[:, i] - y_pred[:, i]
        )

        axes[i].scatter(
            y_pred[:, i],
            residuals,
            alpha=0.65
        )

        axes[i].axhline(
            0,
            linestyle="--"
        )

        axes[i].set(
            title=f"{target.replace('_', ' ').title()} Residuals",
            xlabel="Predicted load",
            ylabel="Actual - Predicted"
        )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "residuals.png",
        dpi=150
    )

    plt.close(fig)

    print("Diagnostic plots saved successfully.")
