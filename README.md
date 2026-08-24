# Freight Rate Prediction

Solution for the freight rate prediction assessment. The model predicts a
load's rate from its lane, distance, equipment, weight, date and market
signals.

## Setup

Requires Python 3.11 or newer.

```bash
python -m pip install -r requirements.txt
```

The assessment CSVs are not committed to this repository. Place the four
provided files in `data/` before running:

```
data/
├── train_test.csv
├── validation.csv
├── validation_predictions_template.csv
└── december_chart_inputs.csv
```

## Running

Validate the model with the time-based backtests:

```bash
python validate.py
```

Fit on the full development set and write both prediction files:

```bash
python predict.py
```

`predict.py` produces `validation_predictions.csv` in the repository root and
fills the `predicted_rate` column of `data/december_chart_inputs.csv`.

Check both files and generate the December chart with the provided scorer:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Layout

| Path | Purpose |
| --- | --- |
| `src/pipeline.py` | Cleaning, feature engineering and the model |
| `validate.py` | Time-based backtests |
| `predict.py` | Fits the final model and writes both prediction files |
| `score.py` | Provided scorer, unmodified |
| `validation_predictions.csv` | Final predictions for the 12,000 validation loads |

## Approach

The development data covers January to October 2025 and the loads requiring
predictions cover November and December, with no overlapping days. The task is
therefore a two-month-ahead forecast, and the validation reflects that: the
model trains on January–August and is scored on the held-out September–October
window, the same two-month gap. Repeating the procedure at earlier cut-offs
confirms the result is not specific to one split point.

Rate per mile is the modelling target rather than the raw rate, which is
dominated by distance. Roughly 1.4% of training labels sit far outside the
distribution with an empty corridor separating them from the genuine rows;
those are excluded from fitting. Negative weights are sign errors and are
corrected. Cities are represented by coordinates rather than names, since the
validation set contains cities absent from training.

The model is a linear backbone carrying a time trend, plus gradient boosting
fitted on its residual. The backbone is what allows the model to extrapolate
past the end of the training window — gradient boosting alone flattens beyond
the dates it has seen, which would leave the December series without its trend.

Held-out performance on September–October: RMSE $61.46, MAE $39.28,
MAPE 1.57%, R² 0.998.
