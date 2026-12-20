# Theory: Decision Tree Regression and Optimization

## 1. Problem formulation

A building is described by eight design features. The project predicts two
continuous responses:

- `heating_load` (UCI target Y1)
- `cooling_load` (UCI target Y2)

This is a **multi-output regression** problem. Scikit-learn's
`DecisionTreeRegressor` can fit both targets in one estimator.

## 2. How a regression tree works

A decision tree repeatedly divides the feature space using rules such as
`overall_height <= 5.0`. At each node it selects a split that reduces impurity
in the target values.

For squared-error regression, a node's impurity is the mean squared deviation
from the node's target mean. A candidate split is useful when its weighted
child impurity is smaller than the parent's impurity.

For a node with targets `y_i`, the prediction in a leaf is the mean target
vector of the training observations in that leaf. A tree therefore creates
piecewise-constant predictions.

## 3. Important hyperparameters

| Hyperparameter | What it controls | Why tune it |
|---|---|---|
| `criterion` | Split-quality measure | Changes how splits are scored |
| `max_depth` | Maximum tree depth | Limits complexity |
| `min_samples_split` | Minimum rows needed to split a node | Avoids weak splits |
| `min_samples_leaf` | Minimum rows in a leaf | Smooths predictions |
| `max_features` | Features considered at a split | Adds constraint/randomness |
| `ccp_alpha` | Cost-complexity pruning strength | Prunes branches that add little value |

A fully grown tree can memorize training data. A shallow/pruned tree is simpler
but may underfit. Cross-validation helps choose a useful trade-off.

## 4. Model-selection design

The project first reserves a test set. Hyperparameter search happens only on
the training partition using shuffled five-fold cross-validation. The search
optimizes negative mean absolute error because lower MAE is easier to interpret
in the target's units. The final test set is evaluated once after selection.

## 5. Metrics

For actual values `y_i` and predictions `ŷ_i`:

- **MAE:** average absolute prediction error; lower is better.
- **RMSE:** square root of mean squared error; penalizes large errors more.
- **R²:** proportion of target variance explained relative to a mean baseline;
  1 is perfect, 0 is mean-baseline performance, and it can be negative.

Because there are two targets, metrics are calculated separately for heating
and cooling. The overall MAE/RMSE and uniform-average R² summarize both.

## 6. Why no feature scaling?

Tree split rules depend on feature ordering and thresholds, not distances.
Scaling is generally unnecessary for decision trees. The dataset is already
numeric and UCI reports no missing values, so this project validates rather
than adds an unnecessary scaling pipeline.
