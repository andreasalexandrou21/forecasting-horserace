from itertools import product
from pathlib import Path
import warnings
from scipy.stats import norm
import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox

from statsmodels.stats.diagnostic import (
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
    "M1_Levels_NoUnemp": (Y, BASE),
    "M2_Levels_Unemp": (Y, WITH_UNEMP),
    "M3_Diff_NoUnemp": (DY, BASE),
    "M4_Diff_Unemp": (DY, WITH_UNEMP),
    "M5_Levels_VIX_Manufacturing": (Y, WITH_ACTIVITY),
    "M6_Diff_VIX_Manufacturing": (DY, WITH_ACTIVITY),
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
    # Interpolate missing Greek government bond yields
    raw["yield_observed"] = raw[Y].notna()
    raw[Y] = raw[Y].interpolate(method="linear", limit_area="inside")
    # Calculate yield changes and naive forecasts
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

        if pd.isna(raw.at[month, Y]) or pd.isna(previous):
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
def diebold_mariano(scores, model_a, model_b):

    # 1. Select the actual values and two forecasts
    df = scores[
        ["actual", model_a, model_b]
    ].dropna()
    # 2. Forecast errors
    e_a = df["actual"] - df[model_a]
    e_b = df["actual"] - df[model_b]
    # 3. Squared-error loss differential
    d = e_a**2 - e_b**2
    # 4. Number of forecasts
    P = len(d)
    if P < 2:
        raise ValueError("At least two forecasts are required.")
    # 5. Mean loss differential
    d_bar = d.mean()
    # 6. Variance of the mean loss differential
    var_d_bar = d.var(ddof=1) / P
    if not np.isfinite(var_d_bar) or var_d_bar <= 0:
        raise ValueError(
            "Loss differential variance must be positive."
        )
    # 7. Diebold-Mariano statistic
    DM = d_bar / np.sqrt(var_d_bar)
    # 8. Two-sided p-value
    p_value = 2 * norm.sf(abs(DM))

    # 9. Interpretation
    if d_bar > 0:
        better_model = model_b
    elif d_bar < 0:
        better_model = model_a
    else:
        better_model = "Equal sample loss"
    result = {
        "Model_A": model_a,
        "Model_B": model_b,
        "N": P,
        "Mean_Loss_Difference": d_bar,
        "DM_Statistic": DM,
        "p_value": p_value,
        "Lower_Sample_Loss": better_model,
        "Reject_H0_5pct": p_value < 0.05,
    }
    return result
from scipy.stats import norm
import numpy as np
import pandas as pd
import statsmodels.api as sm
def diebold_mariano_hac(scores, model_a, model_b, hac_lags=4):
    # 1. Select the actual yields and model forecasts
    df = scores[
        ["actual", model_a, model_b]
    ].dropna()
    # 2. Forecast errors
    e_a = df["actual"] - df[model_a]
    e_b = df["actual"] - df[model_b]
    # 3. Squared-error loss differential
    d = e_a**2 - e_b**2
    # 4. Number of forecasts
    P = len(d)
    if P < 3:
        raise ValueError("Insufficient forecast observations.")
    # 5. Average loss differential
    d_bar = float(d.mean())
    # ------------------------------------------------
    # A. ORIGINAL DM — NO SERIAL CORRELATION
    # ------------------------------------------------
    var_d_bar = float(d.var(ddof=1) / P)
    if not np.isfinite(var_d_bar) or var_d_bar <= 0:
        raise ValueError("Invalid loss-differential variance.")
    dm_original = d_bar / np.sqrt(var_d_bar)
    p_original = 2 * norm.sf(abs(dm_original))
    # ------------------------------------------------
    # B. HAC-ROBUST DM — NEWEY-WEST
    # ------------------------------------------------
    hac_fit = sm.OLS(
        d.to_numpy(),
        np.ones((P, 1))
    ).fit(
        cov_type="HAC",
        cov_kwds={
            "maxlags": hac_lags,
            "kernel": "bartlett",
            "use_correction": True,
        }
    )
    hac_se = float(hac_fit.bse[0])
    if not np.isfinite(hac_se) or hac_se <= 0:
        raise ValueError("Invalid HAC standard error.")
    dm_hac = d_bar / hac_se
    p_hac = 2 * norm.sf(abs(dm_hac))
    # ------------------------------------------------
    # C. WHICH MODEL HAS LOWER SAMPLE LOSS?
    # ------------------------------------------------
    if d_bar > 0:
        better_model = model_b
    elif d_bar < 0:
        better_model = model_a
    else:
        better_model = "Equal sample loss"
    return {
        "Model_A": model_a,
        "Model_B": model_b,
        "N": P,
        "Mean_Loss_Difference": d_bar,
        "DM_Original": dm_original,
        "p_Original": p_original,
        "DM_HAC": dm_hac,
        "p_HAC": p_hac,
        "Lower_Sample_Loss": better_model,
        "Reject_H0_Original": p_original < 0.05,
        "Reject_H0_HAC": p_hac < 0.05,
    }
# ============================================================
# MAIN — ONE COMPLETE BLOCK PER MODEL AND WINDOW
# ============================================================

def main():
    raw = load_data()
    targets = pd.period_range(EVAL_START, EVAL_END, freq="M", name="month")
    orders = BASE_DIFF.copy()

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
        # Original Diebold-Mariano test
        dm_original = diebold_mariano(
            scores,
            model_a=model,
            model_b="Naive"
        )
        # HAC-robust Diebold-Mariano test
        dm_hac = diebold_mariano_hac(
            scores,
            model_a=model,
            model_b="Naive",
            hac_lags=4
        )
        # Combine the results
        dm_results.append({
            "Model": model,
            "N": dm_original["N"],
            "Mean_Loss_Difference": dm_original["Mean_Loss_Difference"],
            "DM_Original": dm_original["DM_Statistic"],
            "p_Original": dm_original["p_value"],
            "Reject_H0_Original": dm_original["Reject_H0_5pct"],
            "DM_HAC": dm_hac["DM_HAC"],
            "p_HAC": dm_hac["p_HAC"],
            "Reject_H0_HAC": dm_hac["Reject_H0_HAC"],
            "Lower_Sample_Loss": dm_original["Lower_Sample_Loss"],
        })
    # Convert results to a DataFrame
    dm_table = pd.DataFrame(dm_results)
    print("\n" + "=" * 90)
    print("DIEBOLD-MARIANO TESTS — ORIGINAL VS HAC(4)")
    print("H0: Equal expected squared forecast loss")
    print("=" * 90)
    print(
        dm_table.round(4).to_string(index=False)
    )
    # ============================================================
    # COMPARE SIGNIFICANCE DECISIONS
    # ============================================================
    print("\nSIGNIFICANCE COMPARISON\n")
    comparison_table = dm_table[
        [
            "Model",
            "DM_Original",
            "p_Original",
            "DM_HAC",
            "p_HAC",
            "Reject_H0_Original",
            "Reject_H0_HAC",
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
            "Warning: Standard HAC treats adjacent retained "
            "observations as consecutive. HAC results require "
            "calendar-aware handling of the gaps."
        )
    first, last = scores.index[0], scores.index[-1]
    excluded = targets.difference(scores.index)
    naive_rmse = np.sqrt((scores["actual"] - scores["Naive"]).pow(2).mean())
    print(f"\nInitial training for lag selection: {TRAIN_START} to {TRAIN_END}")
    print(f"Requested OOS period: {EVAL_START} to {EVAL_END} ({len(targets)} months)")
    print(f"Common OOS period: {first} to {last} (N={len(scores)})")
    print("Excluded months:", ", ".join(map(str, excluded)) or "None")
    print(f"Naive benchmark RMSE (previous month's yield): {fmt(naive_rmse)} pp")
    print(f"M6 differencing: VIX d={orders['vix']}; manufacturing d={orders['manufacturing_growth']}")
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
    main()