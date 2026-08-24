"""Freight rate prediction pipeline.

The model predicts rate per mile on a log scale rather than the raw rate.
Raw `posted_rate` is dominated by `distance` (r = 0.91), which hides every
other effect; dividing it out first makes the remaining structure visible.

Two pieces make up the model:

* a linear backbone that carries the features with a known functional form,
  including a linear time trend.  The trend is what lets the model
  extrapolate past the end of the training window -- gradient boosting
  cannot do that on its own, it flattens out at the last date it saw.
* a gradient boosting stage fitted on the backbone residual, which picks up
  geography and any curvature the linear part misses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

EPOCH = pd.Timestamp("2025-01-01")
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

# Rate-per-mile ratios outside this band are treated as corrupted labels.
# The observed distribution is empty between 0.5-0.7 and 1.5-2.0, so the
# exact cut points do not matter much -- anything inside the gap works.
CLEAN_LOW, CLEAN_HIGH = 0.6, 1.8
DISTANCE_BINS = 50


def load(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """Look-up table of city -> (lat, lon).

    Coordinates are fixed per city in this dataset, so the December file --
    which ships without lat/lon columns -- can have them filled back in.
    """
    parts = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            cols = [side, f"{side}_lat", f"{side}_lon"]
            if all(c in frame.columns for c in cols):
                part = frame[cols].copy()
                part.columns = ["city", "lat", "lon"]
                parts.append(part)
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def clean_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose label sits in the injected-outlier clusters.

    Rate per mile is compared against the median for its distance bin.  Real
    loads land within roughly +/-30% of that median; the corrupted rows sit
    at 2-6x or 0.2-0.5x with a clean gap in between.
    """
    work = frame.copy()
    rpm = work["posted_rate"] / work["distance"]
    bins = pd.qcut(work["distance"], DISTANCE_BINS, labels=False, duplicates="drop")
    baseline = rpm.groupby(bins).transform("median")
    ratio = rpm / baseline
    return work[ratio.between(CLEAN_LOW, CLEAN_HIGH)].copy()


def quote_centre(frame: pd.DataFrame) -> float:
    """Centre of the V-shaped `quote_signal` effect.

    Rate per mile is high at both extremes of `quote_signal` and lowest in
    the middle, so the distance from the centre is the useful quantity, not
    the raw value.  The centre is chosen to maximise the correlation between
    |quote_signal - centre| and log rate per mile.
    """
    target = np.log(frame["posted_rate"] / frame["distance"])
    grid = np.arange(1.90, 2.20, 0.005)
    scores = [abs(np.corrcoef((frame["quote_signal"] - c).abs(), target)[0, 1]) for c in grid]
    return float(grid[int(np.argmax(scores))])


class Defaults:
    """Imputation values and fitted constants, learned on training data only."""

    def __init__(self, frame: pd.DataFrame, coords: pd.DataFrame):
        self.weight = float(frame["weight"].abs().median())
        self.market_index = float(frame["market_index"].median())
        self.quote_signal = float(frame["quote_signal"].median())
        self.centre = quote_centre(frame)
        self.coords = coords


def build_features(frame: pd.DataFrame, defaults: Defaults) -> pd.DataFrame:
    """Feature matrix shared by both model stages."""
    out = pd.DataFrame(index=frame.index)

    out["log_distance"] = np.log(frame["distance"])

    # Negative weights are sign errors -- magnitudes are in the normal range.
    weight = frame["weight"].abs().fillna(defaults.weight)
    out["log_weight"] = np.log(weight)

    market = frame["market_index"].fillna(defaults.market_index)
    out["market_index"] = market

    quote = frame["quote_signal"].fillna(defaults.quote_signal)
    out["quote_dev"] = (quote - defaults.centre).abs()
    out["quote_dev_sq"] = out["quote_dev"] ** 2

    # Days since the start of the series: the term the backbone extrapolates.
    out["t"] = (frame["date"] - EPOCH).dt.days.astype(float)

    for name in EQUIPMENT[1:]:
        out[f"equip_{name.replace(' ', '_')}"] = (frame["equipment"] == name).astype(float)

    # Geography, resolved through the city look-up so the December file and
    # the eight validation-only cities are all covered.
    for side in ("pickup", "delivery"):
        cities = frame[side]
        out[f"{side}_lat"] = cities.map(defaults.coords["lat"]).astype(float)
        out[f"{side}_lon"] = cities.map(defaults.coords["lon"]).astype(float)

    return out


BACKBONE_COLS = [
    "log_distance",
    "log_weight",
    "market_index",
    "quote_dev",
    "quote_dev_sq",
    "t",
    "equip_Flatbed",
    "equip_Reefer",
]


class RateModel:
    """Linear backbone plus gradient boosted residual, on log rate per mile."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.defaults: Defaults | None = None
        self.coefficients: np.ndarray | None = None
        self.booster: HistGradientBoostingRegressor | None = None
        self.smearing = 1.0

    def fit(self, frame: pd.DataFrame, coords: pd.DataFrame) -> "RateModel":
        clean = clean_labels(frame)
        self.defaults = Defaults(clean, coords)

        features = build_features(clean, self.defaults)
        target = np.log(clean["posted_rate"] / clean["distance"]).to_numpy()

        design = self._design(features)
        self.coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        residual = target - design @ self.coefficients

        # The booster deliberately does not see `t`.  Inside the training
        # window it would fit the trend twice; past the window it would
        # predict a constant and fight the backbone's extrapolation.
        self.booster = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=600,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=self.seed,
        )
        self.booster.fit(features.drop(columns="t"), residual)

        # Duan smearing: exp() of a mean log-prediction is a median, not a
        # mean, so it needs a correction to be unbiased on the dollar scale.
        final = residual - self.booster.predict(features.drop(columns="t"))
        self.smearing = float(np.mean(np.exp(final)))
        return self

    def _design(self, features: pd.DataFrame) -> np.ndarray:
        matrix = features[BACKBONE_COLS].to_numpy(dtype=float)
        return np.column_stack([np.ones(len(matrix)), matrix])

    def predict_log_rpm(self, frame: pd.DataFrame) -> np.ndarray:
        assert self.defaults is not None and self.booster is not None
        features = build_features(frame, self.defaults)
        linear = self._design(features) @ self.coefficients
        return linear + self.booster.predict(features.drop(columns="t"))

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predicted rate in dollars."""
        rpm = np.exp(self.predict_log_rpm(frame)) * self.smearing
        return rpm * frame["distance"].to_numpy(dtype=float)
