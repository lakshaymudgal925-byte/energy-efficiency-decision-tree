# Model Card

## Model
A scikit-learn `DecisionTreeRegressor` trained as a multi-output regressor.

## Intended use
Educational demonstration and exploratory estimation of heating and cooling
loads for building configurations similar to those represented in the UCI
Energy Efficiency dataset.

## Not intended for
Building-code compliance, HVAC sizing, construction specifications, safety
decisions, financial decisions, or replacing a qualified building-energy
professional.

## Data
Tsanas and Xifara's UCI Energy Efficiency dataset: 768 simulated building
configurations, eight design features, and two continuous target values.
The dataset is licensed CC BY 4.0. See the README for citation.

## Evaluation
A fixed random 80/20 train/test split is used. Hyperparameters are selected
with five-fold shuffled cross-validation on training data only. The held-out
test metrics are written to `outputs/metrics.json` after execution.

## Limitations
- The dataset is small and simulated rather than a sample of all real buildings.
- A single decision tree can be unstable when the training sample changes.
- Results may not generalize to climates, construction methods, or building
  designs absent from the dataset.
- Feature importance is a model-specific impurity measure, not causal evidence.
- Predictions outside the training feature ranges are not supported by the app.

## Ethical and operational notes
Do not present outputs as guaranteed energy savings or certified engineering
estimates. Record dataset and package versions when reproducing results.
