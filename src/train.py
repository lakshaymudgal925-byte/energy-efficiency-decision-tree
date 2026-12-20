
"""Train, tune, evaluate, and persist a multi-output Decision Tree Regression model."""

import json
import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    KFold,
    RandomizedSearchCV,
)
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    MODEL_PATH,
    METADATA_PATH,
    OUTPUT_DIR,
    PREDICTIONS_PATH,
    TUNING_RESULT_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    RANDOM_STATE,
    TEST_SIZE,
    create_project_dirs,
)

from src.data_preparation import load_data, get_xy

from src.evaluation import (
    calculate_metrics,
    save_metrics,
    save_diagnostic_plots,
)


def main() -> None:
    """Execute the complete training and evaluation pipeline."""

    # ------------------------------------------------
    # 1. Create project directories
    # ------------------------------------------------

    create_project_dirs()

    print("\nLoading Energy Efficiency dataset...")

    df = load_data()

    X, y = get_xy(df)

    print(f"Dataset shape: {df.shape}")
    print(f"Features: {len(FEATURE_COLUMNS)}")
    print(f"Targets: {TARGET_COLUMNS}")

    # ------------------------------------------------
    # 2. Split dataset into training and testing sets
    # ------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    print(f"\nTraining rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")

    # ------------------------------------------------
    # 3. Train baseline Decision Tree
    # ------------------------------------------------

    print("\nTraining baseline Decision Tree...")

    baseline = DecisionTreeRegressor(
        random_state=RANDOM_STATE
    )

    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    # ------------------------------------------------
    # 4. Define hyperparameter search space
    # ------------------------------------------------

    parameter_distributions = {
        "criterion": [
            "squared_error",
            "absolute_error",
            "poisson",
        ],

        "max_depth": [
            None, 2, 3, 4, 5, 6, 8, 10, 12
        ],

        "min_samples_split": [
            2, 4, 6, 8, 10, 15, 20
        ],

        "min_samples_leaf": [
            1, 2, 3, 4, 5, 8, 10, 12
        ],

        "max_features": [
            None, "sqrt", "log2", 0.7, 0.9
        ],

        "ccp_alpha": [
            0.0, 0.0001, 0.001, 0.005, 0.01, 0.02
        ],
    }

    # ------------------------------------------------
    # 5. Configure cross-validation
    # ------------------------------------------------

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # ------------------------------------------------
    # 6. Hyperparameter optimization
    # ------------------------------------------------

    print("\nStarting RandomizedSearchCV...")

    search = RandomizedSearchCV(
        estimator=DecisionTreeRegressor(
            random_state=RANDOM_STATE
        ),

        param_distributions=parameter_distributions,

        n_iter=60,

        scoring="neg_mean_absolute_error",

        cv=cv,

        random_state=RANDOM_STATE,

        n_jobs=-1,

        verbose=1,

        refit=True,

        return_train_score=True,

        error_score="raise",
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    print("\nHyperparameter optimization completed.")

    print("\nBest parameters:")
    print(search.best_params_)

    # ------------------------------------------------
    # 7. Evaluate optimized model
    # ------------------------------------------------

    optimized_predictions = best_model.predict(X_test)

    optimized_metrics = calculate_metrics(
        y_test,
        optimized_predictions
    )

    # ------------------------------------------------
    # 8. Save trained model
    # ------------------------------------------------

    joblib.dump(
        best_model,
        MODEL_PATH
    )

    print(f"\nModel saved: {MODEL_PATH}")

    # ------------------------------------------------
    # 9. Save cross-validation results
    # ------------------------------------------------

    cv_results = pd.DataFrame(search.cv_results_)

    cv_results = cv_results.sort_values(
        by="rank_test_score"
    )

    cv_results.to_csv(
        TUNING_RESULT_PATH,
        index=False
    )

    # ------------------------------------------------
    # 10. Save evaluation metrics
    # ------------------------------------------------

    save_metrics({
        "baseline": baseline_metrics,
        "optimized": optimized_metrics,
    })

    # ------------------------------------------------
    # 11. Save actual and predicted values
    # ------------------------------------------------

    predictions = pd.DataFrame(
        index=y_test.index
    )

    for i, target in enumerate(TARGET_COLUMNS):

        predictions[f"actual_{target}"] = (
            y_test[target].to_numpy()
        )

        predictions[f"predicted_{target}"] = (
            optimized_predictions[:, i]
        )

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    # ------------------------------------------------
    # 12. Calculate feature importance
    # ------------------------------------------------

    importance = pd.Series(
        best_model.feature_importances_,
        index=FEATURE_COLUMNS,
        name="importance"
    )

    # ------------------------------------------------
    # 13. Generate diagnostic plots
    # ------------------------------------------------

    print("\nGenerating diagnostic plots...")

    save_diagnostic_plots(
        y_test,
        optimized_predictions,
        importance
    )

    # ------------------------------------------------
    # 14. Save model metadata
    # ------------------------------------------------

    metadata = {
        "model_type": "DecisionTreeRegressor",
        "multi_output": True,
        "targets": TARGET_COLUMNS,
        "features": FEATURE_COLUMNS,
        "best_params": search.best_params_,
        "best_cv_neg_mean_absolute_error": float(
            search.best_score_
        ),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": RANDOM_STATE,
    }

    METADATA_PATH.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    # ------------------------------------------------
    # 15. Print final evaluation report
    # ------------------------------------------------

    print("\n" + "=" * 55)
    print("BASELINE TEST METRICS")
    print("=" * 55)

    print(
        json.dumps(
            baseline_metrics,
            indent=4
        )
    )

    print("\n" + "=" * 55)
    print("OPTIMIZED TEST METRICS")
    print("=" * 55)

    print(
        json.dumps(
            optimized_metrics,
            indent=4
        )
    )

    print("\n" + "=" * 55)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 55)

    print("\nBest parameters:")
    print(search.best_params_)

    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved metadata: {METADATA_PATH}")
    print(f"Saved metrics: {OUTPUT_DIR}")
    print(f"Saved predictions: {PREDICTIONS_PATH}")
    print(f"Saved tuning results: {TUNING_RESULT_PATH}")


if __name__ == "__main__":
    main()
