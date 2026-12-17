"""Shared data, models and evaluation.

Both app.py and reproduce.py import from here, so the numbers they show match by
construction. New models go in run_mean_race as extra columns.
"""

from functools import cache
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from scipy.stats import jarque_bera, kurtosis, skew
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey,
    acorr_ljungbox,
    het_arch,
)
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

from src.ols import ols_horserace as ols

DATA_PATH = Path(__file__).parent / "data" / "greece_10y_monthly.csv"
# OLS regressors. src/ols reads data/fred_raw_v2.csv, the same series plus VIX and
# manufacturing; the selected model (M3) only needs inflation, Bund and interbank.
FRED_PATH = Path(__file__).parent / "data" / "fred_raw.csv"
OLS_MODEL = "M3_Diff_NoUnemp"  # selected in src/ols, expanding window
OLS_NAMES = {"inflation": "infl", "german_yield": "Bund", "interbank": "interbank"}
INPUT_NAMES = {
    "inflation": "Inflation",
    "german_yield": "German 10Y yield",
    "interbank": "Greek interbank rate",
}
MIN_EVAL = 60  # months: at least five years of out-of-sample forecasts
MIN_EST = 60  # the game keeps at least five years to estimate on
MAX_EVAL = 78  # ARIMA and GARCH were chosen on the data before the last 78 months
HORIZONS = (1, 3)  # months ahead
DEFAULT_EVAL = 78  # the last ~25% of 310 months
# Identified on the initial estimation sample by the Box-Jenkins workflow in
# arima_identify.py. The level model ARIMA(4,1,0) failed Jarque-Bera (kurtosis 34) and
# ARCH-LM, so the model is fitted on 100 x log(yield) with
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
    Filled by linear interpolation.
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
        # Back to % with exp, which gives the median forecast.
        values.append(np.exp(value / 100) if spec.get("log") else value)

    forecast = pd.Series(values, index=y.index[-n_eval:], name="ARIMA")
    return forecast, spec


def load_regressors(y):
    """The raw frame src/ols expects (PeriodIndex, its column names), from fred_raw.csv.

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
    """M3 lag selection by BIC on TRAIN_START..TRAIN_END, run once and held fixed."""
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
    Expanding window from TRAIN_START, on the rows complete on every candidate lag. garch=True: same regression, estimated jointly with GARCH(1,1)-t errors."""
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
    """Direct h-step OLS on the M3 terms, coefficients re-estimated at every origin."""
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
    board["R² vs naive"] = 1 - board["RMSE ratio"] ** 2  # 1 - MSE model / MSE naive
    board.attrs["tests"] = mean_race_tests(fc, h)
    board.attrs["arima_spec"] = arima_spec
    board.attrs["ols_spec"] = ols_spec
    return fc, board


def mean_race_tests(fc, h):
    """Each model against naive, then the two mean models against each other.
    Negative DM statistic = the first model has the lower loss."""
    pairs = [(m, "Naive") for m in ("ARIMA", "OLS", "OLS-GARCH")] + [("ARIMA", "OLS")]
    rows = {}
    for a, b in pairs:
        e_a, e_b = fc["Actual"] - fc[a], fc["Actual"] - fc[b]
        sq_stat, sq_p = dm_test(e_a**2, e_b**2, h)
        abs_stat, abs_p = dm_test(abs(e_a), abs(e_b), h)
        rows[f"{a} vs {b}"] = {
            "DM (squared)": sq_stat,
            "p (squared)": sq_p,
            "DM (absolute)": abs_stat,
            "p (absolute)": abs_p,
            # Clark-West only applies when b is a special case of a, as the random walk is.
            "Clark-West p": np.nan
            if b != "Naive"
            else cw_test(fc["Actual"], fc[b], fc[a], h)[1],
        }
    return pd.DataFrame(rows).T.rename_axis("Comparison")


def mean_verdict(board):
    """The mean race in plain words: who beats naive, who loses, and what the tests say."""
    ratio = board["RMSE ratio"].drop("Naive").sort_values()
    text = []
    for m, r in ratio.items():
        if m == ratio.index[0] and r < 1:
            text.append(f"{m} has the lowest RMSE, {1 - r:.1%} below naive.")
        elif r < 1:
            text.append(f"{m} beats naive by {1 - r:.1%}.")
        else:
            text.append(f"{m} loses to naive by {r - 1:.1%}.")
    if ratio.iloc[0] >= 1:
        text.insert(0, "No model beats naive.")
    tests = board.attrs["tests"]
    dm = [m for m in ratio.index if tests.loc[f"{m} vs Naive", "p (squared)"] < 0.05]
    cw = [m for m in ratio.index if tests.loc[f"{m} vs Naive", "Clark-West p"] < 0.05]
    text.append(
        "On squared errors at the 5% level, the Diebold-Mariano test finds "
        f"{' and '.join(dm) or 'no model'} significantly different from naive, and the "
        f"Clark-West test favours {' and '.join(cw) or 'no model'} over naive."
    )
    return " ".join(text)


# Volatility race. Units: variance of the monthly change in 100 x log(yield),
# i.e. (% change)^2, the scale the ARIMA residuals live on.
GARCH_LABEL = "ARIMA-GARCH(1,1)-t"
VOL_BENCH = "Rolling 60m"
ROLL = 60


def qlike(f, proxy):
    """QLIKE loss: zero when the forecast equals the proxy, robust to proxy noise."""
    return proxy / f - np.log(proxy / f) - 1


def long_run_variance(d, h):
    """Newey-West long-run variance of d with max(h-1, 1) lags."""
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
    """Clark-West (2007) test for nested models, e.g. the random walk inside ARIMA.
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


def vol_verdict(board):
    """The volatility race in plain words."""
    g = board.loc["GARCH"]
    text = []
    for loss in ("QLIKE", "RMSE"):
        r, p = g[f"{loss} ratio"], g[f"DM p {loss}"]
        text.append(
            f"On {loss}, GARCH {'beats' if r < 1 else 'loses to'} the rolling variance by "
            f"{abs(r - 1):.1%} ({'' if p < 0.05 else 'not '}significant at the 5% level)."
        )
    return " ".join(text)


def describe_data(y):
    """Descriptive statistics of the yield and the OLS inputs, full sample."""
    raw = load_regressors(y)
    data = raw[[ols.Y, *INPUT_NAMES]].rename(
        columns={ols.Y: "Greek 10Y yield", **INPUT_NAMES}
    )
    table = pd.DataFrame(
        {
            "Mean": data.mean(),
            "Std dev": data.std(),
            "Min": data.min(),
            "Max": data.max(),
            "Skewness": skew(data),
            "Kurtosis": kurtosis(data, fisher=False),
        }
    )
    return data.to_timestamp(), table.rename_axis("Series")


def unit_root_tests(y):
    """ADF (H0: unit root) and KPSS (H0: stationary) with a constant, on each series and its
    first difference, over the sample its model was chosen on."""
    raw = load_regressors(y).loc[: ols.TRAIN_END]
    series = {
        "Log yield (ARIMA)": 100 * np.log(y.iloc[:-DEFAULT_EVAL]),
        "Yield (OLS)": raw[ols.Y],
        **{name: raw[c] for c, name in INPUT_NAMES.items()},
    }
    rows = {}
    for name, s in series.items():
        row = {}
        for label, x in (("level", s), ("change", s.diff().dropna())):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # KPSS p-values are capped at 0.01 / 0.10
                row[f"ADF p ({label})"] = adfuller(x, regression="c", autolag="AIC")[1]
                row[f"KPSS p ({label})"] = kpss(x, regression="c", nlags="auto")[1]
        one = (
            row["ADF p (level)"] >= 0.05
            and row["ADF p (change)"] < 0.05 <= row["KPSS p (change)"]
        )
        row["Result"] = "I(1)" if one else "Unclear"
        rows[name] = row
    return pd.DataFrame(rows).T.rename_axis("Series")


def residual_tests(u, lags, model_df=0, ols_fit=None):
    """Autocorrelation, ARCH effects and normality of residuals (standardised for GARCH).
    For a regression, Breusch-Godfrey replaces Ljung-Box on the residuals."""
    if ols_fit is None:
        lb = acorr_ljungbox(u, lags=[lags], model_df=model_df)
        auto = (f"Ljung-Box ({lags} lags)", lb.iloc[0, 0], lb.iloc[0, 1])
    else:
        bg, bg_p, _, _ = acorr_breusch_godfrey(ols_fit, nlags=lags)
        auto = (f"Breusch-Godfrey ({lags} lags)", bg, bg_p)
    lb2 = acorr_ljungbox(u**2, lags=[lags])
    lm, lm_p, _, _ = het_arch(u, nlags=lags)
    jb, jb_p = jarque_bera(u)
    rows = [
        (*auto, "Autocorrelation", "No autocorrelation"),
        (
            f"Ljung-Box, squared ({lags} lags)",
            lb2.iloc[0, 0],
            lb2.iloc[0, 1],
            "Volatility clusters",
            "No clustering",
        ),
        (f"ARCH-LM ({lags} lags)", lm, lm_p, "ARCH effects", "No ARCH effects"),
        ("Jarque-Bera", jb, jb_p, "Not normal", "Normal"),
    ]
    table = pd.DataFrame(
        {
            name: {
                "Statistic": stat,
                "p value": p,
                "Result": rejected if p < 0.05 else passed,
            }
            for name, stat, p, rejected, passed in rows
        }
    ).T
    table.loc["Kurtosis"] = [kurtosis(u, fisher=False), np.nan, "Normal = 3"]
    return table.rename_axis("Test")


def coef_table(params, se, pvalues, names):
    return pd.DataFrame(
        {
            "Estimate": np.asarray(params),
            "Std. error": np.asarray(se),
            "p value": np.asarray(pvalues),
        },
        index=pd.Index(names, name="Coefficient"),
    )


def garch_coefs(fit, names=()):
    """Coefficients of a GARCH(1,1)-t, with the persistence alpha + beta as the last row."""
    table = coef_table(
        fit.params, fit.std_err, fit.pvalues, [*names, "ω", "α", "β", "ν (Student-t)"]
    )
    table.loc["α + β"] = [table.loc["α"].iloc[0] + table.loc["β"].iloc[0], np.nan, np.nan]
    return table


def diagnostics(y):
    """Coefficients, residual tests and residuals of each model, fitted once on the sample it
    was chosen on: ARIMA and its GARCH up to the evaluation window, OLS up to January 2015."""
    z = 100 * np.log(y.iloc[:-DEFAULT_EVAL])
    spec = BOX_JENKINS_SPEC
    exog = (z.index == spec["dummy"]).astype(float)
    arima = fit_arima(z, spec["order"], spec["trend"], exog)
    u = arima.resid.iloc[1:]  # the first residual is just the first level
    garch = arch_model(u, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")

    _, data, config = ols_setup()
    fit = config["fit"]
    # Newey-West standard errors: the residuals are autocorrelated and heteroskedastic.
    robust = fit.get_robustcov_results(
        cov_type="HAC", maxlags=4, use_correction=True, use_t=True
    )
    terms = ["Constant"] + [f"Δ {INPUT_NAMES[v]} (t-{lag})" for v, lag in config["terms"]]
    train = data.loc[fit.resid.index]
    ols_garch = arch_model(
        train[ols.DY],
        x=train[config["features"]],
        mean="LS",
        vol="GARCH",
        p=1,
        q=1,
        dist="t",
        rescale=False,
    ).fit(disp="off")
    return {
        "ARIMA": {
            "coefs": coef_table(
                arima.params, arima.bse, arima.pvalues, ["March 2020 dummy", "MA(1)", "σ²"]
            ),
            "tests": residual_tests(u, 12, model_df=1),
            "resid": u,
        },
        "GARCH": {
            "coefs": garch_coefs(garch),
            "tests": residual_tests(garch.std_resid, 10),
            "resid": garch.std_resid,
        },
        "OLS": {
            "coefs": coef_table(robust.params, robust.bse, robust.pvalues, terms),
            "tests": residual_tests(fit.resid, 4, ols_fit=fit),
            "resid": fit.resid.to_timestamp(),
        },
        "OLS-GARCH": {
            "coefs": garch_coefs(ols_garch, terms),
            "tests": residual_tests(ols_garch.std_resid, 4),
            "resid": ols_garch.std_resid.to_timestamp(),
        },
    }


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
    # At h=1 the direct OLS is the src/ols M3 Expanding forecast, month for month.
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

    # At h=1 the OLS-GARCH forecast is the one from src/ols/models_tests_garch.py.
    m = pd.Period("2025-11", freq="M")
    g_raw = ols_garch.load_data()
    g_data = ols_garch.build_features(g_raw, ols_garch.BASE_DIFF)
    _, rows = ols_garch.forecast(g_raw, g_data, config, [m], None)
    theirs = ols_garch.forecast_m3_garch(g_raw, g_data, config, [m], rows)[0]
    assert np.isclose(ols_direct_forecast(m - 1, 1, garch=True), theirs[m], atol=1e-4)
    # The verdict must name the winner and the loser the right way round.
    toy = pd.DataFrame({"RMSE ratio": {"Naive": 1.0, "ARIMA": 0.9, "OLS": 1.2}})
    toy.attrs["tests"] = pd.DataFrame(
        {"p (squared)": [0.2, 0.01], "Clark-West p": [0.01, 0.9]},
        index=["ARIMA vs Naive", "OLS vs Naive"],
    )
    text = mean_verdict(toy)
    assert "ARIMA has the lowest RMSE, 10.0% below" in text and "OLS loses to naive by 20.0%" in text
    assert "finds OLS significantly" in text and "favours ARIMA over" in text
    # The OLS diagnostics are the ones src/ols/models_tests_garch.py prints.
    tests = diagnostics(y)["OLS"]["tests"]["Statistic"]
    assert np.isclose(tests["Breusch-Godfrey (4 lags)"], 17.5336, atol=1e-3)
    assert np.isclose(tests["ARCH-LM (4 lags)"], 33.6489, atol=1e-3)
    print(format_ols_spec(config))
    print("horserace self-check passed (including ARIMA and OLS alignment)")
