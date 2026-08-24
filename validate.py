"""Time-based validation of the freight rate model.

`train_test.csv` covers January to October 2025 and `validation.csv` covers
November and December, with no overlap.  The real task is therefore a
two-month-ahead forecast, and the validation split has to look the same:
holding out a random sample of rows would score a much easier problem and
report a number that does not transfer.

The backtest below trains on January-August and scores September-October,
which is the same two-month gap.  A rolling set of earlier cut-offs checks
that the result is not specific to one arbitrary split point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.pipeline import RateModel, city_coordinates, clean_labels, load

TRAIN_PATH = "data/train_test.csv"
VALIDATION_PATH = "data/validation.csv"
HOLDOUT_MONTHS = 2


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "mape": float(np.mean(np.abs(error / actual)) * 100),
        "r2": float(1 - np.sum(error**2) / np.sum((actual - actual.mean()) ** 2)),
    }


def split_at(frame: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    end = cutoff + pd.DateOffset(months=HOLDOUT_MONTHS)
    train = frame[frame["date"] < cutoff]
    test = frame[(frame["date"] >= cutoff) & (frame["date"] < end)]
    return train, test


def evaluate(train: pd.DataFrame, test: pd.DataFrame, coords: pd.DataFrame) -> dict[str, float]:
    model = RateModel().fit(train, coords)
    predicted = model.predict(test)
    # Scored against clean labels: the ~1.4% corrupted rows are unpredictable
    # noise, so including them measures the corruption, not the model.
    clean = clean_labels(test)
    return metrics(clean["posted_rate"].to_numpy(), predicted[test.index.isin(clean.index)])


def main() -> None:
    train_all = load(TRAIN_PATH)
    validation = load(VALIDATION_PATH)
    coords = city_coordinates(train_all, validation)

    print("Development data:", train_all["date"].min().date(), "->", train_all["date"].max().date())
    print("Scoring data:    ", validation["date"].min().date(), "->", validation["date"].max().date())
    print(f"Rows: {len(train_all):,} development, {len(validation):,} to predict")

    dropped = len(train_all) - len(clean_labels(train_all))
    print(f"Corrupted labels removed from training: {dropped:,} ({dropped / len(train_all):.2%})\n")

    print("Rolling two-month-ahead backtests")
    print(f"{'train through':>14} {'holdout':>17} {'rows':>7} {'RMSE':>9} {'MAE':>8} {'MAPE':>7} {'R2':>7}")
    cutoffs = pd.to_datetime(["2025-07-01", "2025-08-01", "2025-09-01"])
    for cutoff in cutoffs:
        train, test = split_at(train_all, cutoff)
        if test.empty:
            continue
        score = evaluate(train, test, coords)
        window = f"{test['date'].min():%b %d}-{test['date'].max():%b %d}"
        print(
            f"{cutoff - pd.Timedelta(days=1):%Y-%m-%d} {window:>17} {len(test):>7,} "
            f"{score['rmse']:>9.2f} {score['mae']:>8.2f} {score['mape']:>6.2f}% {score['r2']:>7.4f}"
        )

    print("\nPrimary split - train Jan-Aug, hold out Sep-Oct")
    train, test = split_at(train_all, pd.Timestamp("2025-09-01"))
    score = evaluate(train, test, coords)
    for name, value in score.items():
        print(f"  {name.upper():5s} {value:,.4f}")


if __name__ == "__main__":
    main()
