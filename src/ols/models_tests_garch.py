from itertools import product
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from statsmodels import stats
from scipy import stats as scipy_stats
import statsmodels.api as sm
from arch import arch_model
from scipy.stats import norm

from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    acorr_breusch_godfrey,
    het_breuschpagan,
    het_white,
    het_arch,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import (
    durbin_watson,
    jarque_bera,
    omni_normtest,
)
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "fred_raw_v2.csv"

TRAIN_START = pd.Period("2001-01", freq="M")
TRAIN_END = pd.Period("2015-01", freq="M")
EVAL_START = pd.Period("2015-02", freq="M")
EVAL_END = pd.Period("2025-11", freq="M")

ALPHA = 0.05
MAX_LAG = 6
BG_LAGS = 4
HAC_LAGS = 4
GARCH_MIN_OBS = 36  # Minimum consecutive months for each GARCH refit
ROLLING_VAR = 60     # Variance benchmark: last 60 fitted mean residuals

Y = "gr10y_yield_pct"
DY = "dy"

COLUMNS = {
    "inflation": "gr_hicp_annual_rate_pct",
    "german_yield": "de10y_yield_pct",
    "interbank": "gr3m_interbank_pct",
    "unemployment": "gr_unemployment_pct",
    "vix": "VIXCLS",
    "manufacturing_growth": "GRCPRMNTO01GYSAM",
}

BASE = ("inflation", "german_yield", "interbank")
WITH_UNEMP = (*BASE, "unemployment")
WITH_ACTIVITY = (*BASE, "vix", "manufacturing_growth")

MODELS = {
    # "M1_Levels_NoUnemp": (Y, BASE),
    # "M2_Levels_Unemp": (Y, WITH_UNEMP),
    "M3_Diff_NoUnemp": (DY, BASE),
    # "M4_Diff_Unemp": (DY, WITH_UNEMP),
    # "M5_Levels_VIX_Manufacturing": (Y, WITH_ACTIVITY),
    # "M6_Diff_VIX_Manufacturing": (DY, WITH_ACTIVITY),
}

WINDOWS = {"Expanding": None, "Rolling_60": 60, "Rolling_120": 120}
MIN_LAG = {"manufacturing_growth": 2}

BASE_DIFF = {
    "inflation": 1,
    "german_yield": 1,
    "interbank": 1,
    "unemployment": 2,
}

TEST_ERRORS = (
    ValueError,
    TypeError,
    AssertionError,
    ZeroDivisionError,
    FloatingPointError,
    np.linalg.LinAlgError,
)


# ============================================================
# DATA AND MODEL SPECIFICATIONS
# ============================================================

def load_data():
    raw = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    raw.columns = raw.columns.str.strip()
    raw = raw.rename(columns={
        c: "date" for c in raw.columns
        if c.lower() in {"date", "observation_date"}
    })

    required = ["date", Y, *COLUMNS.values()]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns in {DATA_PATH.name}: {missing}")

    raw = raw[required].copy()
    dates = pd.to_datetime(raw.pop("date"), errors="raise")
    if dates.isna().any():
        raise ValueError("The CSV contains missing dates.")

    raw.index = pd.PeriodIndex(dates, freq="M", name="month")
    if raw.index.has_duplicates:
        raise ValueError("The CSV contains more than one row for a month.")

    raw = raw.sort_index().apply(pd.to_numeric, errors="coerce")
    raw = raw.replace([np.inf, -np.inf], np.nan)
    raw = raw.rename(columns={column: key for key, column in COLUMNS.items()})

    calendar = pd.period_range(TRAIN_START, EVAL_END, freq="M", name="month")
    raw = raw.reindex(calendar)
    # Match the dashboard's modelling series, but retain which yields were actually
    # observed. An interpolated value is usable only after its right-hand month is known.
    raw["yield_observed"] = raw[Y].notna()
    raw[Y] = raw[Y].interpolate(method="linear", limit_area="inside")
    raw[DY] = raw[Y].diff()
    raw["naive"] = raw[Y].shift(1)
    return raw


def difference(series, order):
    for _ in range(order):
        series = series.diff()
    return series


def choose_difference(series, name):
    notes = []

    for order in range(3):
        transformed = difference(series, order)
        valid = transformed.notna()
        groups = valid.ne(valid.shift(fill_value=False)).cumsum()
        sample = max(
            (block.dropna() for _, block in transformed.groupby(groups)),
            key=len,
            default=transformed.iloc[:0],
        )

        if len(sample) < 30 or sample.nunique() < 2:
            notes.append(f"d={order}: insufficient usable data")
            continue

        try:
            adf_p = adfuller(sample, regression="c", autolag="AIC")[1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InterpolationWarning)
                kpss_p = kpss(sample, regression="c", nlags="auto")[1]
        except TEST_ERRORS as exc:
            notes.append(f"d={order}: {exc}")
            continue

        notes.append(f"d={order}: ADF p={adf_p:.4g}, KPSS p={kpss_p:.4g}")
        if adf_p < ALPHA <= kpss_p:
            return order

    raise ValueError(
        f"No differencing order passed both tests for {name}. "
        + "; ".join(notes)
    )


def feature(variable, lag):
    return f"{variable}_lag{lag}"


def build_features(raw, orders):
    data = raw[[Y, DY]].copy()
    for variable in COLUMNS:
        series = difference(raw[variable], orders.get(variable, 0))
        for lag in range(MIN_LAG.get(variable, 1), MAX_LAG + 1):
            data[feature(variable, lag)] = series.shift(lag)
    return data

def is_consecutive_months(index):
    """Check that every adjacent observation is one calendar month apart."""
    return len(index) <= 1 or bool(np.all(np.diff(index.asi8) == 1))


def fit_m3_garch(train, regressors):
    """Fit regression-Student-t GARCH(1,1) on an exact, consecutive sample."""
    required = [DY, *regressors]
    if train[required].isna().any().any():
        raise ValueError("Training sample contains missing M3 target/regressors")
    if not is_consecutive_months(train.index):
        raise ValueError("GARCH training months are not consecutive")
    if len(train) < GARCH_MIN_OBS:
        raise ValueError(f"GARCH requires at least {GARCH_MIN_OBS} observations")

    model = arch_model(
        train[DY].astype(float),
        x=train[regressors].astype(float),
        mean="LS", vol="GARCH", p=1, q=1,
        dist="t", rescale=False,
    )
    return model.fit(disp="off", show_warning=False)


def forecast_m3_garch(raw, data, config, targets, ols_rows):
    """
    One-month-ahead joint regression-GARCH forecasts, refitted each month.

    Use EXACTLY the OLS M3 expanding-window estimation rows for each month,
    so the regressor choice and sample are matched. No future target is used.
    Missing calendar months are NOT silently compressed into GARCH time.
    """
    features = config["features"]
    predictions = pd.Series(np.nan, index=targets, dtype=float,
                            name="M3_GARCH_Expanding")
    volatility = pd.Series(np.nan, index=targets, dtype=float,
                           name="M3_GARCH_Volatility")
    rolling_variance = pd.Series(np.nan, index=targets, dtype=float,
                                 name="Rolling_60_Variance")
    status = {}
    persistence = {}

    for month in targets:
        if month not in ols_rows:
            status[month] = "No valid matched OLS forecast / training rows"
            continue
        train_index = ols_rows[month]
        if train_index[-1] != month - 1:
            status[month] = "Training sample does not end at forecast origin"
            continue
        if not is_consecutive_months(train_index):
            status[month] = "Calendar gap in training sample: skipped"
            continue

        train = data.loc[train_index, [DY, *features]].copy()
        if train.isna().any().any():
            status[month] = "Missing values in matched training sample"
            continue
        if len(train) < GARCH_MIN_OBS:
            status[month] = "Insufficient consecutive training observations"
            continue

        prev = raw.at[month, "naive"]
        next_x = data.loc[month, features]
        if not raw.at[month, "yield_observed"] or not raw.at[month - 1, "yield_observed"] \
                or pd.isna(prev) or next_x.isna().any():
            status[month] = "Missing actual, previous yield or future regressor"
            continue

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                fit = fit_m3_garch(train, features)
            if fit.convergence_flag != 0:
                status[month] = f"GARCH convergence flag {fit.convergence_flag}"
                continue

            # The arch API expects a mapping: regressor name -> 1x1 array.
            # Inputs are known at the origin because they were lagged in build_features.
            future_x = {name: np.array([[float(next_x[name])]])
                        for name in features}
            fc = fit.forecast(horizon=1, x=future_x, reindex=False)
            mean_change = float(fc.mean.iloc[-1, 0])
            forecast_variance = float(fc.variance.iloc[-1, 0])
            benchmark_variance = float(np.mean(fit.resid.iloc[-ROLLING_VAR:] ** 2))

            if not np.isfinite(mean_change) or not np.isfinite(forecast_variance) \
                    or forecast_variance <= 0 or not np.isfinite(benchmark_variance) \
                    or benchmark_variance <= 0:
                status[month] = "Non-finite GARCH forecast"
                continue
            predictions.at[month] = float(prev) + mean_change
            volatility.at[month] = np.sqrt(forecast_variance)
            rolling_variance.at[month] = benchmark_variance
            persistence[month] = float(fit.params["alpha[1]"]
                                       + fit.params["beta[1]"])
            status[month] = "OK"
        except (ValueError, KeyError, TypeError, FloatingPointError,
                np.linalg.LinAlgError) as exc:
            status[month] = f"Fit/forecast error: {exc}"

    return (predictions, volatility, rolling_variance,
            pd.Series(status), pd.Series(persistence))


def print_garch_diagnostics(fitted):
    print("\n" + "=" * 76)
    print("M3 GARCH(1,1) — INITIAL ESTIMATION AND STANDARDISED RESIDUAL CHECKS")
    print("=" * 76)
    print(fitted.summary())
    print("Convergence flag:", fitted.convergence_flag)
    persistence = (fitted.params["alpha[1]"] + fitted.params["beta[1]"])
    print(f"Alpha + Beta: {persistence:.10f}")
    if persistence >= 0.999:
        print("WARNING: Persistence near unity; do not infer a finite long-run variance.")

    std_resid = (fitted.resid / fitted.conditional_volatility).dropna()
    arch_stat, arch_p, _, _ = het_arch(std_resid, nlags=4)
    print(f"Post-GARCH ARCH LM (4): statistic={arch_stat:.4f}, p={arch_p:.4f}")
    print("Ljung-Box: standardised residuals (lag 4)")
    print(acorr_ljungbox(std_resid, lags=[4], return_df=True))
    print("Ljung-Box: squared standardised residuals (lag 4)")
    print(acorr_ljungbox(std_resid**2, lags=[4], return_df=True))


def forecast_accuracy(data, candidates):
    records = []
    for name in candidates:
        error = data["actual"] - data[name]
        mse = float((error ** 2).mean())
        records.append({
            "Model": name, "N": len(error),
            "RMSE_pp": np.sqrt(mse),
            "MAE_pp": float(error.abs().mean()),
            "R2_vs_Naive": 1 - mse / float(
                ((data["actual"] - data["Naive"])**2).mean()
            ) if name != "Naive" else 0.0,
        })
    return pd.DataFrame(records).sort_values("RMSE_pp")


def variance_qlike(forecast_variance, squared_error):
    """One-step Gaussian QLIKE; smaller is better for the same squared-error proxy."""
    if (forecast_variance <= 0).any() or forecast_variance.isna().any():
        raise ValueError("Variance forecasts must be positive and finite")
    return np.log(forecast_variance) + squared_error / forecast_variance


def design(data, features):
    x = data.loc[:, features].copy()
    x.insert(0, "const", 1.0)
    return x


def fit_ols(train, target, features):
    return sm.OLS(train[target], design(train, features), missing="raise").fit()


def select_model(name, target, variables, data):
    choices = [
        (1,) if name.startswith(("M5_", "M6_")) and variable in BASE
        else range(MIN_LAG.get(variable, 1), MAX_LAG + 1)
        for variable in variables
    ]

    required = [target] + [
        feature(variable, lag)
        for variable, options in zip(variables, choices)
        for lag in range(MIN_LAG.get(variable, 1), max(options) + 1)
    ]

    # Use the same initial rows for every candidate in this BIC search.
    train = data.loc[TRAIN_START:TRAIN_END].dropna(subset=required)
    if len(train) <= len(required) - 1 + 10:
        raise ValueError(f"{name}: too few complete initial training rows.")

    best = None
    best_bic = np.inf

    for orders in product(*choices):
        terms = [
            (variable, lag)
            for variable, last_lag in zip(variables, orders)
            for lag in range(MIN_LAG.get(variable, 1), last_lag + 1)
        ]
        features = [feature(variable, lag) for variable, lag in terms]
        fit = fit_ols(train, target, features)

        if (
            fit.model.rank == len(features) + 1
            and np.isfinite(fit.bic)
            and fit.bic < best_bic
        ):
            best_bic = fit.bic
            best = {
                "target": target,
                "terms": terms,
                "features": features,
                "required": required,
            }

    if best is None:
        raise ValueError(f"{name}: no valid BIC candidate.")

    return best


# ============================================================
# ONE-MONTH-AHEAD FORECASTS
# ============================================================

def estimation_start(origin, width):
    return TRAIN_START if width is None else max(
        TRAIN_START, origin - (width - 1)
    )


def forecast(raw, data, config, targets, width):
    target = config["target"]
    features = config["features"]
    predictions = pd.Series(np.nan, index=targets, dtype=float)
    used_rows = {}

    for month in targets:
        origin = month - 1
        start = estimation_start(origin, width)
        next_row = data.loc[[month]]
        previous = raw.at[month, "naive"]

        # July 2015 is filled for later estimation, but it is never scored as an
        # actual observation. August is also skipped: its July origin was not known.
        if not raw.at[month, "yield_observed"] or not raw.at[origin, "yield_observed"] \
                or pd.isna(previous):
            continue
        if next_row[features].isna().any().any():
            continue

        train = data.loc[start:origin].dropna(subset=config["required"])
        if len(train) <= len(features) + 10:
            continue

        fit = fit_ols(train, target, features)
        if fit.model.rank < len(features) + 1:
            continue

        prediction = float(fit.predict(design(next_row, features)).iloc[0])
        if target == DY:
            prediction += previous

        if np.isfinite(prediction):
            predictions.at[month] = prediction
            used_rows[month] = train.index

    return predictions, used_rows


# ============================================================
# OUTPUT HELPERS
# ============================================================

def scalar(value):
    return float(np.asarray(value).item())


def fmt(value):
    value = scalar(value)
    return "N/A" if np.isnan(value) else f"{value:.4f}"


def p_text(p):
    if not np.isfinite(p):
        return "N/A"
    return "<0.0001" if p < 0.0001 else fmt(p)


def decision(p):
    if not np.isfinite(p):
        return "N/A"
    return "Reject H0" if p < ALPHA else "Do not reject H0"


def print_test(name, null, test=None, reason=None):
    print(f"  {name} | H0: {null}")

    if reason is None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                statistic, p = test()

            statistic, p = scalar(statistic), scalar(p)
            if np.isfinite(statistic) and np.isfinite(p) and 0 <= p <= 1:
                print(
                    f"    Statistic={fmt(statistic)} | "
                    f"p={p_text(p)} | {decision(p)}"
                )
                return
            reason = "non-finite statistic or invalid p-value"
        except TEST_ERRORS as exc:
            reason = str(exc) or type(exc).__name__

    print(f"    Statistic=N/A | p=N/A | decision=N/A — {reason}")


def print_equation(config, orders):
    differenced = config["target"] == DY
    lhs = "ΔY[t]" if differenced else "Y[t]"
    terms = []

    for i, (variable, lag) in enumerate(config["terms"], start=1):
        order = orders.get(variable, 0) if differenced else 0
        prefix = ("", "Δ", "Δ²")[order]
        terms.append(f"β{i}·{prefix}{variable}[t-{lag}]")

    print(f"  {lhs} = β0 + " + " + ".join(terms[:2]))
    for i in range(2, len(terms), 2):
        print("       + " + " + ".join(terms[i:i + 2]))
    print("       + ε[t]")


def oos_r2(mse, reference_mse):
    return 1 - mse / reference_mse if reference_mse > 0 else np.nan


def print_metrics(fit, scores, label, target, forecast_month):
    residuals = np.asarray(fit.resid)
    x = fit.model.exog
    actual = scores["actual"]
    errors = actual - scores[label]

    mse = errors.pow(2).mean()
    mean_mse = (actual - actual.mean()).pow(2).mean()
    naive_mse = (actual - scores["Naive"]).pow(2).mean()
    _, _, skewness, kurtosis = jarque_bera(residuals)

    print("\nMETRICS")
    month_label = forecast_month.strftime("%b %Y")
    print(
        f"  OLS R² = {fmt(fit.rsquared)} "
        f"(in-sample; fit used for {month_label} forecast)"
        f" | Adjusted R² = {fmt(fit.rsquared_adj)}"
    )
    print(f"  AIC={fmt(fit.aic)} | BIC={fmt(fit.bic)}")

    scale = "changes" if target == DY else "levels"
    print(f"  In-sample RMSE ({scale}): {fmt(np.sqrt(np.mean(residuals**2)))} pp")
    print(f"  OOS RMSE (levels): {fmt(np.sqrt(mse))} pp")
    print(f"  OOS MAE (levels): {fmt(errors.abs().mean())} pp")
    print(f"  OOS R² vs period mean: {fmt(oos_r2(mse, mean_mse))}")
    print(f"  OOS R² vs naive: {fmt(oos_r2(mse, naive_mse))}")
    print(f"  Condition number (unscaled): {fmt(fit.condition_number)}")
    print(
        f"  Residual skewness={fmt(skewness)} | "
        f"Excess kurtosis={fmt(kurtosis - 3)}"
    )

    print("  VIF by regressor:")
    for j, name in enumerate(fit.model.exog_names):
        if name == "const":
            continue
        try:
            with np.errstate(divide="ignore", invalid="ignore"):
                vif = variance_inflation_factor(x, j)
            print(f"    {name}: {fmt(vif)}")
        except TEST_ERRORS as exc:
            print(f"    {name}: N/A — {exc}")


# ============================================================
# DIAGNOSTICS AND REGRESSOR RELEVANCE
# ============================================================

def robust_results(fit, gaps):
    if gaps:
        return fit.get_robustcov_results(cov_type="HC3", use_t=True)

    return fit.get_robustcov_results(
        cov_type="HAC",
        maxlags=HAC_LAGS,
        use_correction=True,
        use_t=True,
    )


def ramsey_reset(fit, gaps):
    # Centering and scaling preserve the joint RESET restriction.
    fitted = np.asarray(fit.fittedvalues, dtype=float)
    scale = fitted.std()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("fitted values have no usable variation")

    z = (fitted - fitted.mean()) / scale
    x_aug = np.column_stack((fit.model.exog, z**2, z**3))
    n, k = x_aug.shape

    if n <= k:
        raise ValueError("insufficient residual degrees of freedom")
    if np.linalg.matrix_rank(x_aug) < k:
        raise ValueError("augmented regression is rank deficient")

    augmented = sm.OLS(fit.model.endog, x_aug, missing="raise").fit()
    robust = robust_results(augmented, gaps)

    restrictions = np.eye(k)[-2:]
    result = robust.f_test(restrictions)
    return result.fvalue, result.pvalue


def print_diagnostics(fit, gaps):
    residuals = np.asarray(fit.resid)
    x = fit.model.exog
    n, k = x.shape
    print(f"\nDIAGNOSTIC TESTS — {ALPHA:.0%} level")

    print_test(
        "Breusch–Pagan (Koenker LM)",
        "constant error variance",
        lambda: het_breuschpagan(residuals, x, robust=True)[:2],
    )

    def white_test():
        i, j = np.triu_indices(k)
        white_x = x[:, i] * x[:, j]
        if not np.isfinite(white_x).all():
            raise ValueError("non-finite auxiliary regressors")
        if np.linalg.matrix_rank(white_x) >= n:
            raise ValueError("no residual degrees of freedom in auxiliary regression")
        return het_white(residuals, x)[:2]

    print_test("White (LM)", "constant error variance", white_test)
    print_test(
        "Jarque–Bera",
        "normally distributed errors",
        lambda: jarque_bera(residuals)[:2],
    )
    print_test(
        "Omnibus",
        "normally distributed errors",
        lambda: omni_normtest(residuals),
        reason="requires at least 8 observations" if n < 8 else None,
    )

    bg_reason = None
    if gaps:
        bg_reason = "estimation months are not consecutive"
    elif n <= k + BG_LAGS + 1:
        bg_reason = "too few observations for the auxiliary regression"

    print_test(
        f"Breusch–Godfrey (LM, {BG_LAGS} lags)",
        f"no residual serial correlation through lag {BG_LAGS}",
        lambda: acorr_breusch_godfrey(fit, nlags=BG_LAGS)[:2],
        reason=bg_reason,
    )

    print("  Durbin–Watson | Reference: no first-order serial correlation")
    if gaps:
        print("    Statistic=N/A | p=N/A | decision=N/A — calendar gaps")
    else:
        print(f"    Statistic={fmt(durbin_watson(residuals))} | p=N/A | descriptive only")

    covariance = "HC3" if gaps else f"HAC, {HAC_LAGS} lags"
    print_test(
        f"Ramsey RESET (F, {covariance})",
        "the coefficients on squared and cubed fitted values are jointly zero",
        lambda: ramsey_reset(fit, gaps),
    )
    # ============================================================
    # ARCH LM TEST
    # ============================================================
    arch_reason = None
    if gaps:
        arch_reason = (
            "Estimation months are not consecutive."
        )
    print_test(
        "ARCH LM (4 lags)",
        "No ARCH effects in regression residuals",
        lambda: het_arch(
            np.asarray(fit.resid),
            nlags=4,
        )[:2],
        reason=arch_reason,
    )

def print_relevance(fit, config, gaps):
    covariance = (
        "HC3; heteroskedasticity-robust only"
        if gaps else f"Newey–West HAC, {HAC_LAGS} lags"
    )
    print(f"\nREGRESSOR RELEVANCE — {covariance}")

    try:
        robust = robust_results(fit, gaps)
        names = fit.model.exog_names
        params = robust.params
        tvalues = robust.tvalues
        pvalues = robust.pvalues
    except TEST_ERRORS as exc:
        print(f"  N/A — robust coefficient inference could not be computed: {exc}")
        return

    print("  Two-sided t-tests | H0: coefficient = 0")
    for name, coef, t, p in zip(names, params, tvalues, pvalues):
        if name != "const":
            print(
                f"    {name:<31} Coef={fmt(coef):>9} | t={fmt(t):>8} "
                f"| p={p_text(p):>7} | {decision(p)}"
            )

    groups = {}
    for variable, lag in config["terms"]:
        position = names.index(feature(variable, lag))
        groups.setdefault(variable, []).append(position)

    for variable, positions in groups.items():
        if len(positions) < 2:
            continue

        def joint_test():
            restrictions = np.eye(len(names))[positions]
            result = robust.f_test(restrictions)
            return result.fvalue, result.pvalue

        print_test(
            f"{variable} (joint F, {len(positions)} lags)",
            "all included lag coefficients for this variable are zero",
            joint_test,
        )
def long_run_variance(d, h):
    """Newey-West long-run variance of d with max(h-1, 1) lags."""
    n, lags = len(d), max(h - 1, 1)
    e = d - d.mean()
    return np.sum(e**2) / n + 2 * sum(
        (1 - j / (lags + 1)) * np.sum(e[j:] * e[:-j]) / n for j in range(1, lags + 1)
    )
def diebold_mariano(scores, model_a, model_b, h=1):
    # 1. Select common forecast observations
    df = scores[
        ["actual", model_a, model_b]
    ].dropna()
    # 2. Forecast errors
    e_a = df["actual"] - df[model_a]
    e_b = df["actual"] - df[model_b]
    # 3. Squared-error loss differential
    d = np.asarray(e_a**2) - np.asarray(e_b**2)
    n = len(d)
    # 4. Harvey-Leybourne-Newbold correction
    hln = np.sqrt(
        (n + 1 - 2 * h + h * (h - 1) / n) / n
    )
    # 5. Diebold-Mariano statistic with HAC and HLN
    stat = hln * d.mean() / np.sqrt(
        long_run_variance(d, h) / n
    )
    # 6. Two-sided p-value
    p_value = 2 * scipy_stats.t.sf(abs(stat), n - 1)
    # 7. Identify the model with lower sample loss
    if d.mean() > 0:
        better_model = model_b
    elif d.mean() < 0:
        better_model = model_a
    else:
        better_model = "Equal sample loss"
    # 8. Return results in the original format
    return {
        "Model_A": model_a,
        "Model_B": model_b,
        "N": n,
        "Mean_Loss_Difference": float(d.mean()),
        "DM_Statistic": float(stat),
        "p_value": float(p_value),
        "Lower_Sample_Loss": better_model,
        "Reject_H0_5pct": bool(p_value < 0.05),
    }
def dm_test(loss_a, loss_b, h):
    """Diebold-Mariano test with Newey-West variance
    and Harvey-Leybourne-Newbold correction."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    hln = np.sqrt(
        (n + 1 - 2 * h + h * (h - 1) / n) / n
    )
    stat = hln * d.mean() / np.sqrt(
        long_run_variance(d, h) / n
    )
    return float(stat), float(2 * scipy_stats.t.sf(abs(stat), n - 1))
# ============================================================
# MAIN — ONE COMPLETE BLOCK PER MODEL AND WINDOW
# ============================================================

def main():
    raw = load_data()
    targets = pd.period_range(EVAL_START, EVAL_END, freq="M", name="month")
    orders = BASE_DIFF.copy()
    filled = raw.index[~raw["yield_observed"] & raw[Y].notna()]
    print("Interpolated yield months (training only):",
          ", ".join(map(str, filled)) or "None")

    print("Selecting lags and generating monthly forecasts...")
    for variable in ("vix", "manufacturing_growth"):
        orders[variable] = choose_difference(
            raw.loc[TRAIN_START:TRAIN_END, variable], variable
        )

    prepared = {Y: build_features(raw, {}), DY: build_features(raw, orders)}
    columns = {
        "actual": raw[Y].reindex(targets),
        "Naive": raw["naive"].reindex(targets),
    }
    configurations = {}

    for name, (target, variables) in MODELS.items():
        data = prepared[target]
        config = select_model(name, target, variables, data)

        for window, width in WINDOWS.items():
            label = f"{name}__{window}"
            predictions, rows = forecast(raw, data, config, targets, width)
            if not rows:
                raise ValueError(f"No valid forecasts for {label}.")

            columns[label] = predictions
            configurations[label] = (name, window, width, config, rows)

    scores = pd.DataFrame(columns, index=targets).dropna()
    if scores.empty:
        raise ValueError("No evaluation months are common to all configurations.")
    # ============================================================
    # M3 EXPANDING — INITIAL GARCH FIT + FULL OOS RE-ESTIMATION
    # ============================================================
    m3_label = "M3_Diff_NoUnemp__Expanding"
    if m3_label in configurations:
        _, _, _, m3_config, m3_rows = configurations[m3_label]
        m3_data = prepared[DY]
        m3_features = m3_config["features"]   # EXACT BIC-selected terms
        first_month = scores.index[0]

        # First GARCH fit uses EXACTLY the same rows as the first M3 OLS fit.
        first_train_index = m3_rows[first_month]
        first_train = m3_data.loc[first_train_index, [DY, *m3_features]]
        if is_consecutive_months(first_train.index):
            initial_garch = fit_m3_garch(first_train, m3_features)
            print_garch_diagnostics(initial_garch)
        else:
            print("\nInitial GARCH diagnostic fit skipped: calendar gap in training rows.")

        print("\nRefitting M3 GARCH for each out-of-sample forecast origin...")
        garch_preds, garch_vol, rolling_var, garch_status, garch_persistence = (
            forecast_m3_garch(raw, m3_data, m3_config, targets, m3_rows)
        )
        print("\nM3 GARCH forecast status counts:")
        print(garch_status.value_counts(dropna=False).to_string())
        print("GARCH forecasts generated:", int(garch_preds.notna().sum()),
              "/", len(targets))
        if garch_preds.notna().sum() == 0:
            print("WARNING: No valid GARCH out-of-sample forecasts. "
                  "Inspect the status messages; calendar gaps are not silently bridged.")

        # Keep the original scores unchanged; create a common-date comparison.
        augmented = scores.copy()
        augmented["M3_GARCH_Expanding"] = garch_preds.reindex(scores.index)
        comparison = augmented.dropna(subset=[
            "actual", "Naive", m3_label, "M3_GARCH_Expanding"
        ]).copy()

        if not comparison.empty:
            print("\n" + "=" * 90)
            print("FORECAST ACCURACY: M3 OLS VS M3 GARCH VS NAIVE")
            print("=" * 90)
            print(
                "Common months:", len(comparison),
                "from", comparison.index.min(),
                "to", comparison.index.max()
            )
            core_names = [
                "Naive",
                m3_label,
                "M3_GARCH_Expanding"
            ]
            print(forecast_accuracy(comparison, core_names) 
                  .round(5).to_string(index=False))
            print("\nALL AVAILABLE OLS MODELS + GARCH: SAME-MONTH RMSE RANKING")
            all_names = [
                c for c in comparison.columns
                if c != "actual"
            ]
            print(forecast_accuracy(comparison, all_names)
                .round(5).to_string(index=False)
            )
            # ====================================================
            # CONDITIONAL MEAN — DM TEST WITH HAC + HLN
            # ====================================================
            print("\nGARCH FORECAST LOSS COMPARISONS")
            print("Diebold-Mariano test with Newey-West HAC and HLN")
            print("H0: Equal expected squared forecast loss")
            garch_dm_results = []
            for benchmark in ["Naive", m3_label]:
                dm = diebold_mariano(
                    comparison,
                    model_a="M3_GARCH_Expanding",
                    model_b=benchmark,
                    h=1
                )
                garch_dm_results.append({
                    "Comparison": f"GARCH vs {benchmark}",
                    "N": dm["N"],
                    "Mean_Loss_Difference": dm["Mean_Loss_Difference"],
                    "DM_HLN": dm["DM_Statistic"],
                    "p_value": dm["p_value"],
                    "Lower_Sample_Loss": dm["Lower_Sample_Loss"],
                    "Reject_H0_5pct": dm["Reject_H0_5pct"],
                })
            garch_dm_table = pd.DataFrame(garch_dm_results)
            print(
                garch_dm_table.round(4).to_string(index=False)
            )
            print(
                "\nCaution: these loss-differential tests are exploratory, "
                "particularly for related/nested forecast specifications."
            )
            variance_comparison = pd.DataFrame({
                "proxy": (
                    comparison["actual"]
                    - comparison["M3_GARCH_Expanding"]
                ) ** 2,
                "GARCH": garch_vol.reindex(
                    comparison.index
                ) ** 2,
                "Rolling 60m": rolling_var.reindex(
                    comparison.index
                ),
            }).dropna()
            if not variance_comparison.empty:
                proxy = variance_comparison["proxy"]
                # Calculate QLIKE losses
                garch_loss = variance_qlike(
                    variance_comparison["GARCH"],
                    proxy
                )
                rolling_loss = variance_qlike(
                    variance_comparison["Rolling 60m"],
                    proxy
                )
                # Calculate variance forecast accuracy
                variance_scores = pd.DataFrame([
                    {
                        "Model": name,
                        "N": len(variance_comparison),
                        "Mean_QLIKE": float(loss.mean()),
                        "Variance_RMSE_pp2": float(
                            np.sqrt(np.mean((proxy- variance_comparison[name]) ** 2))),
                    }
                    for name, loss in (
                        ("GARCH", garch_loss),
                        ("Rolling 60m", rolling_loss)
                    )
                ])
                dm_stat, dm_p = dm_test(
                    loss_a=garch_loss,
                    loss_b=rolling_loss,
                    h=1
                )
                print("\n" + "=" * 90)
                print("VARIANCE FORECASTS: GARCH VS ROLLING 60m")
                print("=" * 90)
                print(
                    "Proxy: squared one-step GARCH mean forecast error."
                )
                print(
                    "Lower QLIKE and variance RMSE are better."
                )
                print(
                    variance_scores.round(5).to_string(index=False)
                )
                print("\nQLIKE DIEBOLD-MARIANO TEST — HAC + HLN")
                print(f"DM Statistic: {dm_stat:.4f}")
                print(f"p-value: {dm_p:.4f}")
                if dm_stat < 0:
                    print("Lower sample loss: GARCH")
                elif dm_stat > 0:
                    print("Lower sample loss: Rolling 60m")
                else:
                    print("Equal sample loss")
                if dm_p < 0.05:
                    print("Decision: Reject H0 at 5%")
                else:
                    print("Decision: Do not reject H0 at 5%")
                print(
                    "\nSquared errors are a noisy variance proxy; "
                    "interpret the comparison with that limitation."
                )
        else:
            print(
                "\nNo matched GARCH months available; "
                "cannot rank forecasts."
            )
        # Save full calendar output, including missing GARCH forecasts, for audit.
        output_dir = ROOT / "results"
        output_dir.mkdir(parents=True, exist_ok=True)
        export = pd.DataFrame(index=targets)
        export["actual"] = raw[Y].where(raw["yield_observed"]).reindex(targets)
        export["Naive"] = raw["naive"].where(
            raw["yield_observed"].shift(1, fill_value=False)
        ).reindex(targets)
        export[m3_label] = columns[m3_label].reindex(targets)
        export["M3_GARCH_Expanding"] = garch_preds.reindex(targets)
        export["M3_GARCH_Volatility_pp"] = garch_vol.reindex(targets)
        export["M3_GARCH_Variance_pp2"] = (garch_vol ** 2).reindex(targets)
        export["Rolling_60_Variance_pp2"] = rolling_var.reindex(targets)
        export["GARCH_status"] = garch_status.reindex(targets)
        export["GARCH_alpha_plus_beta"] = garch_persistence.reindex(targets)
        # export.to_csv(output_dir / "m3_garch_oos_forecasts.csv", index_label="month")
        # print("Saved forecast audit:", output_dir / "m3_garch_oos_forecasts.csv")
    else:
        print("M3 Expanding not enabled in MODELS; GARCH extension skipped.")

    # ============================================================
    # DIEBOLD-MARIANO TESTS — ORIGINAL AND HAC
    # ALL MODELS VS NAIVE
    # ============================================================
    dm_results = []
    forecast_models = [
        model
        for model in scores.columns
        if model not in ["actual", "Naive"]
    ]
    for model in forecast_models:
        dm_hln = diebold_mariano(
            scores,
            model_a=model,
            model_b="Naive",
            h=1
        )
        dm_results.append({
            "Model": model,
            "N": dm_hln["N"],
            "Mean_Loss_Difference": dm_hln["Mean_Loss_Difference"],
            "DM_HLN": dm_hln["DM_Statistic"],
            "p_value": dm_hln["p_value"],
            "Lower_Sample_Loss": dm_hln["Lower_Sample_Loss"],
            "Reject_H0_5pct": dm_hln["Reject_H0_5pct"],
        })
    dm_table = pd.DataFrame(dm_results)
    print("\n" + "=" * 90)
    print("DIEBOLD-MARIANO TESTS — HAC WITH HLN CORRECTION")
    print("H0: Equal expected squared forecast loss")
    print("=" * 90)
    print(dm_table.round(4).to_string(index=False))
    # ============================================================
    # COMPARE SIGNIFICANCE DECISIONS
    # ============================================================
    print("\nSIGNIFICANCE SUMMARY — DM-HLN\n")
    comparison_table = dm_table[
        [
            "Model",
            "DM_HLN",
            "p_value",
            "Lower_Sample_Loss",
            "Reject_H0_5pct",
        ]
    ]
    print(
        comparison_table.round(4).to_string(index=False)
    )
    # ============================================================
    # CHECK CALENDAR GAPS
    # ============================================================
    calendar_gaps = np.sum(
        np.diff(scores.index.asi8) != 1
    )
    print("\nCalendar gaps:", calendar_gaps)
    if calendar_gaps > 0:
        print(
            "Calendar gaps detected; DM HAC covariance uses actual calendar "
            "lag distances (with missing months contributing no loss pairs)."
        )
    first, last = scores.index[0], scores.index[-1]
    excluded = targets.difference(scores.index)
    naive_rmse = np.sqrt((scores["actual"] - scores["Naive"]).pow(2).mean())
    print(f"\nInitial training for lag selection: {TRAIN_START} to {TRAIN_END}")
    print(f"Requested OOS period: {EVAL_START} to {EVAL_END} ({len(targets)} months)")
    print(f"Common OOS period: {first} to {last} (N={len(scores)})")
    print("Excluded months:", ", ".join(map(str, excluded)) or "None")
    print(f"Naive benchmark RMSE (previous month's yield): {fmt(naive_rmse)} pp")
    print(f"VIX d={orders['vix']}; manufacturing d={orders['manufacturing_growth']}")
    print("Manufacturing minimum lag: 2 months; release timing is not verified.")
    print("OLS metrics and tests use the fit behind the first common forecast.")
    print("OOS metrics use all common forecast months and are scored in yield levels.")
    print("P-values are exploratory and are not adjusted for BIC selection or multiple tests.")

    for label, (name, window, width, config, rows) in configurations.items():
        target = config["target"]
        train_index = rows[first]
        train = prepared[target].loc[train_index]
        fit = fit_ols(train, target, config["features"])

        origin = first - 1
        start = estimation_start(origin, width)
        gaps = bool(np.any(np.diff(train_index.asi8) != 1))

        print("\n" + "=" * 76)
        print(f"WINDOWS | First common forecast: {first}")
        print(f"  Initial lag-selection window: {TRAIN_START} to {TRAIN_END}")
        print(f"  Diagnostic estimation window: {start} to {origin}")
        print(
            f"  Actual estimation rows: {train_index[0]} to "
            f"{train_index[-1]} (N={len(train)})"
        )
        print(f"  OOS evaluation: {first} to {last} (N={len(scores)}/{len(targets)})")
        if gaps:
            print("  Note: the diagnostic estimation sample has calendar gaps.")

        print(f"\nMODEL: {name} — {window}")
        print_equation(config, orders)
        print_metrics(fit, scores, label, target, forecast_month=first)
        print_diagnostics(fit, gaps)
        print_relevance(fit, config, gaps)

    print(f"\nCompleted {len(configurations)} model-window blocks.")

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
