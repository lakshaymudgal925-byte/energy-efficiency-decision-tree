# Code Walkthrough

Read and create the files in this order. Execute only the commands shown in
the README; modules such as `config.py` and `evaluation.py` are imported.

## 1. `requirements.txt`
Lists the Python packages needed for downloading data, training, metrics,
plots, persistence, and the Streamlit interface.

## 2. `src/config.py`
Centralizes paths, column names, and random seeds. `ROOT_DIR` is computed from
the location of this file, so commands can be run from the project root without
hard-coded machine-specific paths.

## 3. `src/data_loader.py`
Uses `ucimlrepo.fetch_ucirepo(id=242)` to fetch the official UCI dataset.
It renames X1–X8 and Y1–Y2 to readable feature and target names and writes a
local CSV. Run it with `python -m src.data_loader`.

## 4. `src/data_preparation.py`
Checks that the CSV exists, required columns are present, values are numeric,
and no missing values have appeared. `get_xy()` separates the eight inputs
from the two targets.

## 5. `src/evaluation.py`
Calculates MAE, RMSE, and R² per target and overall. It also creates actual vs
predicted, residual, and feature-importance plots.

## 6. `src/train.py`
This is the main training entry point:
- creates project folders and loads data;
- splits train and test partitions;
- fits a default baseline tree;
- tunes a tree with `RandomizedSearchCV`;
- evaluates the best estimator on the untouched test partition;
- saves the model and all reports.

The best estimator is fitted automatically by `RandomizedSearchCV(refit=True)`
on the complete training partition after selecting hyperparameters.

## 7. `src/predict.py`
Loads the persisted model and accepts a dictionary containing all eight
features. It returns a dictionary with heating and cooling predictions.

## 8. `app.py`
Loads the same saved model and offers a Streamlit form. It constrains values
to the ranges present in the downloaded dataset and displays both predictions.

## Execution map

```text
UCI fetch -> local CSV -> schema validation -> train/test split
                                      |
                                      v
                         baseline decision tree
                                      |
                                      v
                         randomized CV search
                                      |
                                      v
                           best decision tree
                                      |
                 +--------------------+------------------+
                 v                    v                  v
             metrics/plots        model.joblib       metadata
                                      |
                             +--------+--------+
                             v                 v
                         predict.py         Streamlit app
```
