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
from arch import arch_model
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA

from src.ols import ols_horserace as ols

DATA_PATH = Path(__file__).parent / "data" / "greece_10y_monthly.csv"
# Regressors for the team OLS. Their scripts read data/fred_raw_v2.csv, the same series plus
# VIX and manufacturing; M3 only needs inflation, Bund and interbank.
FRED_PATH = Path(__file__).parent / "data" / "fred_raw.csv"
OLS_MODEL = "M3_Diff_NoUnemp"  # their pick, with the Expanding window
OLS_NAMES = {"inflation": "infl", "german_yield": "Bund", "interbank": "interbank"}
MIN_EVAL = 60  # brief 2.1: at least 60 monthly out-of-sample forecasts
MIN_EST = 60  # our choice: the game keeps at least 5 years to estimate on
MAX_EVAL = 78  # ARIMA and GARCH were chosen on the data before the last 78 months (brief 2.3)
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


def check_inputs(n_eval, h):
    """Raise ValueError with a readable message instead of letting the app crash."""
    if h not in HORIZONS:
        raise ValueError(f"Horizon must be one of {HORIZONS}, got {h}.")
    if n_eval < MIN_EVAL:
        raise ValueError(
            f"Evaluation window must hold at least {MIN_EVAL} forecasts, got {n_eval}."
        )
    if n_eval > MAX_EVAL:
        raise ValueError(
            f"Evaluation window can hold at most {MAX_EVAL} forecasts, got {n_eval}: "
            "the models were chosen on the data before that."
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


def ols_direct_forecast(origin, h, garch=False):
    """Level forecast for origin+h (Periods) from a direct h-step fit on rows up to origin.
    Expanding window from their TRAIN_START, same rows as theirs (complete on every
    candidate lag). garch=True: same regression, estimated jointly with GARCH(1,1)-t errors."""
    raw, _, config = ols_setup()
    frame = ols_direct_frame(h)
    train = frame.loc[ols.TRAIN_START : origin].dropna(
        subset=["target", *config["required"][1:]]
    )
    x = frame.loc[[origin + h], config["features"]]
    x.insert(0, "const", 1.0)
    if garch:
        fit = arch_model(
            train["target"],
            x=train[config["features"]],
            mean="LS",
            vol="GARCH",
            p=1,
            q=1,
            dist="t",
            rescale=False,
        ).fit(disp="off")
        beta = fit.params.iloc[: x.shape[1]]  # mean equation: const, then the regressors
        return raw.at[origin, ols.Y] + float(x.iloc[0].to_numpy() @ beta.to_numpy())
    fit = ols.make_fitter(train, "target", config["features"]).fit()
    return raw.at[origin, ols.Y] + float(fit.predict(x).iloc[0])


def expanding_ols_forecast(y, n_eval, h, garch=False):
    """Direct h-step OLS on their M3 terms, coefficients re-estimated at every origin."""
    months = y.index[-n_eval:]
    values = [ols_direct_forecast(m - h, h, garch) for m in months.to_period("M")]
    return pd.Series(values, index=months), ols_setup()[2]


def run_mean_race(y, n_eval, h):
    """Forecasts over the evaluation window and the scoreboard (losses and ratios vs naive)."""
    check_inputs(n_eval, h)
    arima, arima_spec = expanding_arima_forecast(y, n_eval, h)
    ols_fc, ols_spec = expanding_ols_forecast(y, n_eval, h)
    fc = pd.DataFrame(
        {
            "Actual": y.iloc[-n_eval:],
            "Naive": naive_forecast(y, n_eval, h),
            "ARIMA": arima,
            "OLS": ols_fc,
            "OLS-GARCH": expanding_ols_forecast(y, n_eval, h, garch=True)[0],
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
    board.attrs["tests"] = mean_race_tests(fc, h)
    board.attrs["arima_spec"] = arima_spec
    board.attrs["ols_spec"] = ols_spec
    return fc, board


def mean_race_tests(fc, h):
    """Each model against naive, then the two mean models against each other (brief 2.4).
    Negative DM statistic = the first model has the lower loss."""
    pairs = [(m, "Naive") for m in ("ARIMA", "OLS", "OLS-GARCH")] + [("ARIMA", "OLS")]
    rows = {}
    for a, b in pairs:
        e_a, e_b = fc["Actual"] - fc[a], fc["Actual"] - fc[b]
        sq_stat, sq_p = dm_test(e_a**2, e_b**2, h)
        abs_stat, abs_p = dm_test(abs(e_a), abs(e_b), h)
        rows[f"{a} vs {b}"] = {
            "DM squared": sq_stat,
            "DM p squared": sq_p,
            "DM absolute": abs_stat,
            "DM p absolute": abs_p,
            # Clark-West only applies when b is a special case of a, as the random walk is.
            "CW p": cw_test(fc["Actual"], fc[b], fc[a], h)[1] if b == "Naive" else np.nan,
        }
    return pd.DataFrame(rows).T.rename_axis("Comparison")


# Volatility race (brief 2.2, 2.4). Units: variance of the monthly change in 100 x log(yield),
# i.e. (% change)^2, the scale the ARIMA residuals live on.
GARCH_LABEL = "ARIMA-GARCH(1,1)-t"
VOL_BENCH = "Rolling 60m"
ROLL = 60


def qlike(f, proxy):
    """QLIKE loss (L12 s.19): zero when the forecast equals the proxy, robust to proxy noise."""
    return proxy / f - np.log(proxy / f) - 1


def long_run_variance(d, h):
    """Newey-West long-run variance of d with max(h-1, 1) lags (L12 s.27-28)."""
    n, lags = len(d), max(h - 1, 1)
    e = d - d.mean()
    return np.sum(e**2) / n + 2 * sum(
        (1 - j / (lags + 1)) * np.sum(e[j:] * e[:-j]) / n for j in range(1, lags + 1)
    )


def dm_test(loss_a, loss_b, h):
    """Diebold-Mariano on d = loss_a - loss_b with a Newey-West variance (max(h-1, 1) lags)
    and the Harvey-Leybourne-Newbold small-sample correction, t(n-1) p-value (two-sided).
    Negative statistic = model a has the lower loss."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = hln * d.mean() / np.sqrt(long_run_variance(d, h) / n)
    return float(stat), float(2 * stats.t.sf(abs(stat), n - 1))


def cw_test(actual, small, big, h):
    """Clark-West test for nested models (L12 s.30-32), e.g. the random walk inside ARIMA.
    The last term removes the noise from estimating the bigger model's extra parameters.
    One-sided normal p-value: small p = the bigger model forecasts better."""
    f = (actual - small) ** 2 - (actual - big) ** 2 + (small - big) ** 2
    f = np.asarray(f)
    stat = f.mean() / np.sqrt(long_run_variance(f, h) / len(f))
    return float(stat), float(stats.norm.sf(stat))


def arima_garch_origin(z, origin, h, spec=None):
    """Fit ARIMA on z up to origin (as in the mean race), then a zero-mean GARCH(1,1)-t on
    its residuals. Returns the one-step ARIMA error at origin+1 (nan past the sample), the
    cumulative h-step GARCH variance and the residuals (two-step: `arch` has no MA term)."""
    spec = spec or BOX_JENKINS_SPEC
    train = z.iloc[: origin + 1]
    exog = future = None
    if spec.get("dummy") and train.index[-1] >= pd.Timestamp(spec["dummy"]):
        exog = (train.index == spec["dummy"]).astype(float)
        future = np.zeros(1)
    fit = fit_arima(train, spec["order"], spec["trend"], exog)
    err = (
        float(z.iloc[origin + 1] - fit.forecast(steps=1, exog=future).iloc[0])
        if origin + 1 < len(z)
        else np.nan
    )
    u = fit.resid.iloc[1:]  # the first residual is just the first level
    garch = arch_model(u, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    var = float(garch.forecast(horizon=h).variance.iloc[-1].sum())
    return err, var, u


def run_vol_race(y, n_eval, h):
    """Variance forecasts for the evaluation targets and the scoreboard (ratios vs rolling 60m).

    Target s, origin s-h. Forecast: the GARCH variance of the next h innovations, summed
    (cumulative variance of the h-step change). Proxy: the realised sum of the squared one-step
    ARIMA forecast errors over s-h+1..s, each from a fit at its own origin (so leakage-free).
    Benchmark: mean of the last 60 squared residuals, times h.
    """
    check_inputs(n_eval, h)
    z = 100 * np.log(y)
    first = len(y) - n_eval
    err, garch, bench = {}, {}, {}
    # One-step errors are needed from first-h+1, GARCH forecasts at origins first-h..len-1-h.
    for origin in range(first - h, len(y) - 1):
        err[origin + 1], var, u = arima_garch_origin(z, origin, h)
        if origin + h < len(y):
            garch[origin + h] = var
            bench[origin + h] = h * float(np.mean(u.iloc[-ROLL:] ** 2))
    targets = range(first, len(y))
    sq = pd.Series(err) ** 2
    fc = pd.DataFrame(
        {
            "Proxy": [sq.loc[s - h + 1 : s].sum() for s in targets],
            VOL_BENCH: [bench[s] for s in targets],
            "GARCH": [garch[s] for s in targets],
        },
        index=y.index[first:],
    )
    rows = {}
    for m in (VOL_BENCH, "GARCH"):
        rows[m] = {
            "QLIKE": float(qlike(fc[m], fc["Proxy"]).mean()),
            "RMSE": rmse(fc["Proxy"] - fc[m]),
        }
    board = pd.DataFrame(rows).T
    board["QLIKE ratio"] = board["QLIKE"] / board.loc[VOL_BENCH, "QLIKE"]
    board["RMSE ratio"] = board["RMSE"] / board.loc[VOL_BENCH, "RMSE"]
    ql_b, sq_b = qlike(fc[VOL_BENCH], fc["Proxy"]), (fc["Proxy"] - fc[VOL_BENCH]) ** 2
    board["DM p QLIKE"] = [np.nan, dm_test(qlike(fc["GARCH"], fc["Proxy"]), ql_b, h)[1]]
    board["DM p RMSE"] = [np.nan, dm_test((fc["Proxy"] - fc["GARCH"]) ** 2, sq_b, h)[1]]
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
    for bad in [(10, 1), (84, 1), (300, 1), (78, 2)]:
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
    assert qlike(np.array([2.0]), np.array([2.0]))[0] == 0
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=200) ** 2, rng.normal(size=200) ** 2
    stat, p = dm_test(a, b + 1, 3)  # a has the lower loss: negative and significant
    assert stat < 0 and p < 0.01 and dm_test(a, b, 1)[1] > 0.05
    # Clark-West: a bigger model with real signal beats the small one, pure noise does not.
    signal, noise = rng.normal(size=200), rng.normal(size=200)
    actual = signal + rng.normal(size=200)
    assert cw_test(actual, 0 * actual, signal, 1)[1] < 0.01
    assert cw_test(actual, 0 * actual, noise, 1)[1] > 0.05
    from src.ols import models_tests_garch as ols_garch

    # At h=1 the OLS-GARCH forecast is the one from Sooraj and Abhin's script.
    m = pd.Period("2025-11", freq="M")
    g_raw = ols_garch.load_data()
    g_data = ols_garch.build_features(g_raw, ols_garch.BASE_DIFF)
    _, rows = ols_garch.forecast(g_raw, g_data, config, [m], None)
    theirs = ols_garch.forecast_m3_garch(g_raw, g_data, config, [m], rows)[0]
    assert np.isclose(ols_direct_forecast(m - 1, 1, garch=True), theirs[m], atol=1e-4)
    print(format_ols_spec(config))
    print("horserace self-check passed (including ARIMA and OLS alignment)")
