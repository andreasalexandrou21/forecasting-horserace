"""Shared data, models and evaluation.

Both app.py and reproduce.py import from here, so the numbers they show match by
construction (brief, section 6.2). New models go in run_mean_race as extra columns.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

DATA_PATH = Path(__file__).parent / "data" / "greece_10y_monthly.csv"
MIN_EVAL = 60  # brief 2.1: at least 60 monthly out-of-sample forecasts
MIN_EST = 60  # our choice: keep at least 5 years to estimate on
HORIZONS = (1, 3)  # brief 2.3: h=1 mandatory, h=3 extra credit for monthly data
DEFAULT_EVAL = 78  # last ~25% of 310 months (brief: 20-30% is a reasonable default)
ARIMA_MAX_P = 2
ARIMA_MAX_Q = 2


def load_data(path=DATA_PATH):
    """Monthly yield series (%), plus the dates that were missing and got filled.

    July 2015 is missing in the OECD series (Greek bank holiday and capital controls).
    Filled by linear interpolation for now; the team may prefer another rule (brief FAQ: document it).
    """
    y = pd.read_csv(path, parse_dates=["date"], index_col="date")[
        "greece_10y_yield_pct"
    ]
    y = y.asfreq("MS")
    filled = y.index[y.isna()]
    return y.interpolate(), filled


def check_inputs(n_obs, n_eval, h):
    """Raise ValueError with a readable message instead of letting the app crash."""
    if h not in HORIZONS:
        raise ValueError(f"Horizon must be one of {HORIZONS}, got {h}.")
    if n_eval < MIN_EVAL:
        raise ValueError(
            f"Evaluation window must hold at least {MIN_EVAL} forecasts, got {n_eval}."
        )
    first_origin_size = n_obs - n_eval - h + 1
    if first_origin_size < MIN_EST:
        raise ValueError(
            f"Evaluation window of {n_eval} leaves {first_origin_size} months available "
            f"at the first h={h} forecast origin "
            f"(need at least {MIN_EST}). Sample has {n_obs} months."
        )


def naive_forecast(y, n_eval, h):
    """Random walk: the forecast of y[t+h] made at origin t is y[t].

    Targets are the last n_eval observations; each uses only data up to its origin.
    """
    return y.shift(h).iloc[-n_eval:]


def rmse(err):
    return float(np.sqrt(np.mean(np.square(err))))


def mae(err):
    return float(np.mean(np.abs(err)))


def arima_candidates(max_p=ARIMA_MAX_P, max_q=ARIMA_MAX_Q):
    """Return the small candidate set considered on initial training data only."""
    candidates = []
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            candidates.append(((p, 0, q), "c"))
            candidates.append(((p, 1, q), "n"))
            candidates.append(((p, 1, q), "t"))
    return candidates


def format_arima_spec(order, trend):
    """Human-readable model label for the dashboard and reproduction output."""
    suffix = {"c": " + mean", "t": " + drift", "n": ""}[trend]
    return f"ARIMA{order}{suffix}"


def fit_arima(y_train, order, trend):
    """Fit one ARIMA model while containing harmless optimiser warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(
            y_train.astype(float),
            order=order,
            trend=trend,
            enforce_stationarity=True,
            enforce_invertibility=True,
        ).fit()


def select_arima_spec(y_train, candidates=None):
    """Select an ARIMA specification by minimum BIC using training data only."""
    candidates = candidates or arima_candidates()
    fitted = []
    for order, trend in candidates:
        try:
            result = fit_arima(y_train, order, trend)
        except (ValueError, np.linalg.LinAlgError):
            continue
        converged = result.mle_retvals.get("converged", True)
        if converged and np.isfinite(result.bic):
            fitted.append((float(result.bic), order, trend))
    if not fitted:
        raise RuntimeError("No ARIMA candidate converged on the initial training sample.")
    bic, order, trend = min(fitted, key=lambda x: x[0])
    return {"order": order, "trend": trend, "bic": bic, "candidates": len(fitted)}


def expanding_arima_forecast(y, n_eval, h, spec=None):
    """Make leakage-free expanding-window forecasts for the evaluation targets.

    For target s, the origin is s-h. The order is selected once at the first
    origin and then held fixed, while coefficients are re-estimated at every origin.
    """
    first_target = len(y) - n_eval
    first_origin = first_target - h
    selection_sample = y.iloc[: first_origin + 1]
    spec = spec or select_arima_spec(selection_sample)

    values = []
    for target in range(first_target, len(y)):
        origin = target - h
        train = y.iloc[: origin + 1]
        result = fit_arima(train, spec["order"], spec["trend"])
        values.append(float(result.forecast(steps=h).iloc[-1]))

    forecast = pd.Series(values, index=y.index[-n_eval:], name="ARIMA")
    return forecast, spec


def run_mean_race(y, n_eval, h):
    """Forecasts over the evaluation window and the scoreboard (losses and ratios vs naive)."""
    check_inputs(len(y), n_eval, h)
    arima, arima_spec = expanding_arima_forecast(y, n_eval, h)
    fc = pd.DataFrame(
        {
            "Actual": y.iloc[-n_eval:],
            "Naive": naive_forecast(y, n_eval, h),
            "ARIMA": arima,
        }
    )
    models = [c for c in fc.columns if c != "Actual"]
    board = pd.DataFrame(
        {
            m: {"RMSE": rmse(fc["Actual"] - fc[m]), "MAE": mae(fc["Actual"] - fc[m])}
            for m in models
        }
    ).T
    board["RMSE ratio"] = board["RMSE"] / board.loc["Naive", "RMSE"]
    board["MAE ratio"] = board["MAE"] / board.loc["Naive", "MAE"]
    board.attrs["arima_spec"] = arima_spec
    return fc, board


if __name__ == "__main__":
    # Self-check: naive forecasts on a known series, and the input guard.
    s = pd.Series(
        [1.0, 2.0, 4.0, 7.0], index=pd.date_range("2020-01-01", periods=4, freq="MS")
    )
    assert naive_forecast(s, 2, 1).tolist() == [2.0, 4.0]
    assert naive_forecast(s, 2, 2).tolist() == [1.0, 2.0]
    assert rmse([3.0, 4.0]) == np.sqrt(12.5) and mae([-3.0, 4.0]) == 3.5
    for bad in [(310, 10, 1), (310, 300, 1), (310, 80, 2)]:
        try:
            check_inputs(*bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    y, filled = load_data()
    assert not y.isna().any() and [d.strftime("%Y-%m") for d in filled] == ["2015-07"]
    # ARIMA(0,1,0) without drift is exactly the naive random walk.
    rw, _ = expanding_arima_forecast(
        y,
        MIN_EVAL,
        1,
        {"order": (0, 1, 0), "trend": "n", "bic": np.nan, "candidates": 1},
    )
    assert np.allclose(rw, naive_forecast(y, MIN_EVAL, 1))
    print("horserace self-check passed (including ARIMA alignment)")
