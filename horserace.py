"""Shared data, models and evaluation.

Both app.py and reproduce.py import from here, so the numbers they show match by
construction (brief, section 6.2). New models go in run_mean_race as extra columns.
"""

from functools import cache
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from src.ols import ols_horserace as ols

DATA_PATH = Path(__file__).parent / "data" / "greece_10y_monthly.csv"
# Regressors for the team OLS. Their script reads data/fred_raw_v2.csv (not committed); M3
# only needs inflation, Bund and interbank, which are all in fred_raw.csv.
FRED_PATH = Path(__file__).parent / "data" / "fred_raw.csv"
OLS_MODEL = "M3_Diff_NoUnemp"  # their pick, with the Expanding window
OLS_NAMES = {"inflation": "infl", "german_yield": "Bund", "interbank": "interbank"}
MIN_EVAL = 60  # brief 2.1: at least 60 monthly out-of-sample forecasts
MIN_EST = 60  # our choice: keep at least 5 years to estimate on
HORIZONS = (1, 3)  # brief 2.3: h=1 mandatory, h=3 extra credit for monthly data
DEFAULT_EVAL = 78  # last ~25% of 310 months (brief: 20-30% is a reasonable default)
# Identified on the initial estimation sample by the Box-Jenkins workflow in
# arima_identify.py. The level model ARIMA(4,1,0) failed Jarque-Bera (kurtosis 34) and
# ARCH-LM, so following the lecture remedies the model is fitted on 100 x log(yield) with
# an outlier dummy for March 2020 (COVID). Re-identified on that series: d = 1 from
# ADF/KPSS, lowest BIC with clean Ljung-Box residuals is ARIMA(0,1,1), no drift.
BOX_JENKINS_SPEC = {
    "order": (0, 1, 1),
    "trend": "n",
    "log": True,
    "dummy": "2020-03",
    "method": "Box-Jenkins",
}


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


def format_arima_spec(spec):
    """Human-readable model label for the dashboard and reproduction output."""
    p, d, q = spec["order"]
    label = f"ARIMA({p},{d},{q})"
    label += {"c": " + mean", "t": " + drift", "n": ""}[spec["trend"]]
    if spec.get("log"):
        label += " on log yield"
    if spec.get("dummy"):
        label += f" + {spec['dummy']} dummy"
    return label


def fit_arima(y_train, order, trend, exog=None):
    """Fit one ARIMA model while containing harmless optimiser warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(
            y_train.astype(float),
            exog=exog,
            order=order,
            trend=trend,
            enforce_stationarity=True,
            enforce_invertibility=True,
        ).fit()


def expanding_arima_forecast(y, n_eval, h, spec=None):
    """Make leakage-free expanding-window forecasts for the evaluation targets.

    For target s, the origin is s-h. The Box-Jenkins order is held fixed, while
    coefficients are re-estimated using only observations available at every origin.
    """
    first_target = len(y) - n_eval
    spec = spec or BOX_JENKINS_SPEC
    z = 100 * np.log(y) if spec.get("log") else y

    values = []
    for target in range(first_target, len(y)):
        origin = target - h
        train = z.iloc[: origin + 1]
        exog = future = None
        # The dummy only enters once its month is in the training window; otherwise it
        # would be a column of zeros. It is 0 in every forecast month.
        if spec.get("dummy") and train.index[-1] >= pd.Timestamp(spec["dummy"]):
            exog = (train.index == spec["dummy"]).astype(float)
            future = np.zeros(h)
        result = fit_arima(train, spec["order"], spec["trend"], exog)
        value = float(result.forecast(steps=h, exog=future).iloc[-1])
        # Back to % with exp (L10/TA5 work in logs; exp gives the median forecast).
        values.append(np.exp(value / 100) if spec.get("log") else value)

    forecast = pd.Series(values, index=y.index[-n_eval:], name="ARIMA")
    return forecast, spec


def load_regressors(y):
    """Their raw frame (PeriodIndex, their column names) built from fred_raw.csv.

    The yield is the dashboard's y (July 2015 interpolated), so Actual and Naive match
    ARIMA. vix / manufacturing_growth are NaN: M3 never uses them, build_features needs them.
    """
    raw = pd.read_csv(FRED_PATH, parse_dates=["date"], index_col="date")
    raw = raw.rename(columns={v: k for k, v in ols.SOURCE_COLUMNS.items()})
    raw = raw.reindex(columns=list(ols.SOURCE_COLUMNS))
    raw.index = raw.index.to_period("M")
    raw[ols.Y] = y.to_period("M")
    raw = raw.loc[ols.TRAIN_START :]
    raw[ols.DY] = raw[ols.Y].diff()
    raw["naive"] = raw[ols.Y].shift(1)
    return raw


@cache
def ols_setup():
    """Their M3 lag selection by BIC on TRAIN_START..TRAIN_END, run once and held fixed."""
    raw = load_regressors(load_data()[0])
    data = ols.build_features(raw, ols.BASE_DIFF_ORDERS)
    target, variables = ols.MODELS[OLS_MODEL]
    return raw, data, ols.select_model(OLS_MODEL, target, variables, data)


def format_ols_spec(config):
    """E.g. "OLS: Δy on Δinfl, ΔBund, Δinterbank (t-1), direct h"."""
    lags = {}
    for variable, lag in config["terms"]:
        lags.setdefault(variable, []).append(lag)
    parts = [
        f"Δ{OLS_NAMES[v]}" + ("" if ls == [1] else f" (t-{min(ls)}..t-{max(ls)})")
        for v, ls in lags.items()
    ]
    common = " (t-1)" if all(ls == [1] for ls in lags.values()) else ""
    return f"OLS: Δy on {', '.join(parts)}{common}, direct h"


@cache
def ols_direct_frame(h):
    """Target y(t) - y(t-h) beside the M3 candidate Δregressors shifted by h-1, so the
    row for target s holds only values known at its origin s-h. At h=1 this is M3."""
    raw, data, config = ols_setup()
    frame = data[config["required"][1:]].shift(h - 1)
    frame["target"] = raw[ols.Y] - raw[ols.Y].shift(h)
    return frame


def ols_direct_forecast(origin, h):
    """Level forecast for origin+h (Periods) from a direct h-step fit on rows up to origin.
    Expanding window from their TRAIN_START, same rows as theirs (complete on every
    candidate lag)."""
    raw, _, config = ols_setup()
    frame = ols_direct_frame(h)
    train = frame.loc[ols.TRAIN_START : origin].dropna(
        subset=["target", *config["required"][1:]]
    )
    fit = ols.make_fitter(train, "target", config["features"]).fit()
    x = frame.loc[[origin + h], config["features"]]
    x.insert(0, "const", 1.0)
    return raw.at[origin, ols.Y] + float(fit.predict(x).iloc[0])


def expanding_ols_forecast(y, n_eval, h):
    """Direct h-step OLS on their M3 terms, coefficients re-estimated at every origin."""
    months = y.index[-n_eval:]
    values = [ols_direct_forecast(m - h, h) for m in months.to_period("M")]
    return pd.Series(values, index=months, name="OLS"), ols_setup()[2]


def run_mean_race(y, n_eval, h):
    """Forecasts over the evaluation window and the scoreboard (losses and ratios vs naive)."""
    check_inputs(len(y), n_eval, h)
    arima, arima_spec = expanding_arima_forecast(y, n_eval, h)
    ols_fc, ols_spec = expanding_ols_forecast(y, n_eval, h)
    fc = pd.DataFrame(
        {
            "Actual": y.iloc[-n_eval:],
            "Naive": naive_forecast(y, n_eval, h),
            "ARIMA": arima,
            "OLS": ols_fc,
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
    board.attrs["ols_spec"] = ols_spec
    return fc, board


if __name__ == "__main__":
    sys.stdout.reconfigure(
        encoding="utf-8"
    )  # Δ in the OLS label; Windows pipes default to cp1252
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
    # ARIMA(0,1,0) without drift is exactly the naive random walk, in levels and in logs.
    for log in (False, True):
        rw, _ = expanding_arima_forecast(
            y,
            MIN_EVAL,
            1,
            {"order": (0, 1, 0), "trend": "n", "log": log, "method": "alignment test"},
        )
        assert np.allclose(rw, naive_forecast(y, MIN_EVAL, 1))
    # At h=1 the direct OLS is their M3 Expanding forecast, month for month.
    raw, data, config = ols_setup()
    mine, _ = expanding_ols_forecast(y, DEFAULT_EVAL, 1)
    theirs, _ = ols.forecast_model(raw, data, config, mine.index.to_period("M"), None)
    assert np.allclose(mine.to_numpy(), theirs.to_numpy())
    assert np.allclose(raw[ols.Y].to_numpy(), y.to_numpy())
    print(format_ols_spec(config))
    print("horserace self-check passed (including ARIMA and OLS alignment)")
