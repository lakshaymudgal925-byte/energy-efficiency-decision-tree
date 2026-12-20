# Building Energy Efficiency — Decision Tree Regression

An end-to-end machine-learning project that predicts **heating load (Y1)** and
**cooling load (Y2)** from eight building-design characteristics using a
multi-output `DecisionTreeRegressor`.

## Dataset

Source: UCI Machine Learning Repository, [Energy Efficiency](https://archive.ics.uci.edu/dataset/242/energy+efficiency), dataset ID 242.

- 768 simulated building configurations
- 8 input features and 2 continuous targets
- No missing values reported by UCI
- Dataset license: CC BY 4.0
- Citation: Tsanas, A. & Xifara, A. (2012). *Energy Efficiency* [Dataset].
  UCI Machine Learning Repository. https://doi.org/10.24432/C51307

**Important context:** These are simulated building configurations, not a live
metering dataset from occupied buildings. Treat predictions as estimates for
design-analysis learning, not certified engineering advice.

## Project structure

```text
energy-efficiency-decision-tree/
├── data/
│   └── raw/                     # downloaded CSV is stored here
├── docs/
│   ├── CODE_WALKTHROUGH.md
│   ├── THEORY.md
│   └── MODEL_CARD.md
├── artifacts/                   # trained model + metadata
├── outputs/                     # metrics, predictions, plots, CV results
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── data_preparation.py
│   ├── evaluation.py
│   ├── train.py
│   └── predict.py
├── app.py
├── requirements.txt
└── README.md
```

## Setup (Windows PowerShell)

Run every command from the project root — the folder containing `app.py` and `src/`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` instead of
activating the environment.

## Execution order

```powershell
# 1. Download from UCI and create data/raw/energy_efficiency.csv
python -m src.data_loader

# 2. Train baseline, tune hyperparameters, evaluate, and save artifacts
python -m src.train

# 3. Run a sample prediction from the saved model
python -m src.predict

# 4. Launch the web app
streamlit run app.py
```

Open the local Streamlit URL printed in the terminal (usually
`http://localhost:8501`).

## What training does

1. Loads and validates the dataset.
2. Splits off a 20% test set; the test set is not used during tuning.
3. Fits a default decision-tree baseline.
4. Runs 5-fold shuffled cross-validation on the training partition using
   `RandomizedSearchCV` and negative MAE as the selection score.
5. Evaluates the selected model on the held-out test set.
6. Saves the model, metadata, test predictions, tuning table, metrics, and plots.

The model predicts both targets jointly. MAE, RMSE, and R² are reported
separately for heating and cooling, plus an overall summary.

## Outputs

- `artifacts/energy_efficiency_multioutput_tree.joblib`
- `artifacts/model_metadata.json`
- `outputs/metrics.json`
- `outputs/tuning_results.csv`
- `outputs/test_predictions.csv`
- `outputs/actual_vs_predicted.png`
- `outputs/feature_importance.png`
- `outputs/residuals.png`

Metrics are generated on your machine when you run training; no performance
numbers are assumed in advance.

## Reproducibility and caveats

- Random seed is fixed in `src/config.py`.
- The model is a single tree, so it is interpretable but can have high variance.
- Hyperparameter search reduces overfitting risk but does not guarantee the
  best possible generalization.
- The dataset contains repeated/simulated building-design patterns. A random
  split measures performance on held-out rows from this dataset, not necessarily
  on new building populations.
- Do not use the demo app for engineering, compliance, or investment decisions.

## Deployment

### Local deployment
Run `streamlit run app.py`.

### Streamlit Community Cloud
1. Push this project to a GitHub repository.
2. Ensure `requirements.txt`, `app.py`, and the `src/` package are committed.
3. In Streamlit Community Cloud, create an app from the repository and set the
   main file path to `app.py`.
4. The model artifact is generated during local training and is git-ignored.
   For a cloud deployment, either commit the generated `.joblib` artifact
   deliberately (only if appropriate for your repository) or add a startup
   training/download step. The simplest reproducible option is to include
   the artifact and its metadata in the deployment repository after training.
5. Keep Python and package versions consistent between training and deployment.

Never load joblib files from untrusted sources.
