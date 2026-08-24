"""Fit on the full development set and write both required prediction files.

Outputs
-------
validation_predictions.csv          load_id,predicted_rate for all 12,000 loads
data/december_chart_inputs.csv      the fixed-load December series, filled in

The December file is the awkward one: it ships without `market_index`,
`quote_signal` or coordinates, so those have to be reconstructed.

* Coordinates are fixed per city, so they come straight from a look-up.
* `market_index` is a daily signal -- almost all of its variance is between
  days rather than within them -- and `validation.csv` carries it for every
  day in December, so the daily level is available.
* `quote_signal` is mostly row-level noise and cannot be recovered for a
  single hypothetical load.

Rather than invent a value for these, each December day is predicted by
replaying the load against every (market_index, quote_signal) pair actually
observed on that date and averaging the resulting rates.  That gives the
expected rate for a typical load on that day.  Averaging the predictions
rather than the inputs matters, because the `quote_signal` effect is convex.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.pipeline import RateModel, city_coordinates, load

TRAIN_PATH = "data/train_test.csv"
VALIDATION_PATH = "data/validation.csv"
TEMPLATE_PATH = "data/validation_predictions_template.csv"
DECEMBER_PATH = "data/december_chart_inputs.csv"
OUTPUT_PATH = "validation_predictions.csv"


def december_predictions(model: RateModel, december: pd.DataFrame, validation: pd.DataFrame) -> np.ndarray:
    """Expected rate for the fixed December load, one value per day."""
    observed = validation.dropna(subset=["quote_signal"])
    rates = []

    for _, row in december.iterrows():
        same_day = observed[observed["date"] == row["date"]]
        if same_day.empty:  # no December day is missing, but stay safe
            same_day = observed

        replicas = pd.DataFrame(
            {
                "pickup": row["pickup"],
                "delivery": row["delivery"],
                "distance": float(row["distance"]),
                "equipment": row["equipment"],
                "weight": float(row["weight"]),
                "date": row["date"],
                "market_index": same_day["market_index"].to_numpy(),
                "quote_signal": same_day["quote_signal"].to_numpy(),
            }
        )
        rates.append(float(np.mean(model.predict(replicas))))

    return np.array(rates)


def main() -> None:
    train = load(TRAIN_PATH)
    validation = load(VALIDATION_PATH)
    coords = city_coordinates(train, validation)

    model = RateModel().fit(train, coords)
    print(f"Trained on {len(train):,} loads ({train['date'].min():%Y-%m-%d} to {train['date'].max():%Y-%m-%d})")

    # --- validation predictions -------------------------------------------
    validation = validation.assign(predicted_rate=model.predict(validation))
    template = pd.read_csv(TEMPLATE_PATH)
    rates = template[["load_id"]].merge(
        validation[["load_id", "predicted_rate"]], on="load_id", how="left"
    )
    if rates["predicted_rate"].isna().any():
        raise SystemExit("ERROR: some template load_id values were not predicted")

    rates.to_csv(OUTPUT_PATH, index=False)
    print(
        f"Wrote {OUTPUT_PATH}: {len(rates):,} rows, "
        f"${rates['predicted_rate'].min():,.2f} to ${rates['predicted_rate'].max():,.2f}"
    )

    # --- December fixed-load series ---------------------------------------
    december = load(DECEMBER_PATH)
    predicted = december_predictions(model, december, validation)

    output = pd.read_csv(DECEMBER_PATH)
    output["predicted_rate"] = np.round(predicted, 2)
    output.to_csv(DECEMBER_PATH, index=False)
    print(
        f"Wrote {DECEMBER_PATH}: {len(output)} days, "
        f"${predicted.min():,.2f} to ${predicted.max():,.2f}"
    )


if __name__ == "__main__":
    main()
