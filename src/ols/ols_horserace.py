from itertools import product
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "fred_raw_v2.csv"
OUTPUT_DIR = ROOT / "outputs" / "ols"

TRAIN_START = pd.Period("2001-01", freq="M")
TRAIN_END = pd.Period("2015-01", freq="M")
EVAL_START = TRAIN_END + 1
EVAL_END_REQUESTED = pd.Period("2026-11", freq="M")

MAX_LAG = 6
MAX_DIFFERENCE = 2
ALPHA = 0.05
CW_HAC_LAGS = 4

Y = "gr10y_yield_pct"
DY = "dy"

SOURCE_COLUMNS = {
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

WINDOWS = {
    "Expanding": None,
    "Rolling_60": 60,
    "Rolling_120": 120,
}

MODELS = {
    "M1_Levels_NoUnemp": (Y, BASE),
    "M2_Levels_Unemp": (Y, WITH_UNEMP),
    "M3_Diff_NoUnemp": (DY, BASE),
    "M4_Diff_Unemp": (DY, WITH_UNEMP),
    "M5_Levels_VIX_Manufacturing": (Y, WITH_ACTIVITY),
    "M6_Diff_VIX_Manufacturing": (DY, WITH_ACTIVITY),
}

FIXED_BASE_LAG_MODELS = {
    "M5_Levels_VIX_Manufacturing",
    "M6_Diff_VIX_Manufacturing",
}

MIN_LAG = {"vix": 1, "manufacturing_growth": 2}

BASE_DIFF_ORDERS = {
    "inflation": 1,
    "german_yield": 1,
    "interbank": 1,
    "unemployment": 2,
}

CW_COMPARISONS = {
    "M2_Levels_Unemp": "M1_Levels_NoUnemp",
    "M4_Diff_Unemp": "M3_Diff_NoUnemp",
}

SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


# ============================================================
# DATA AND TRANSFORMATIONS
# ============================================================

def load_data():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"CSV not found: {DATA_PATH}")

    raw = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    raw.columns = raw.columns.str.strip()
    raw = raw.rename(columns={
        c: "date" for c in raw.columns
        if c.lower() in {"date", "observation_date"}
    })

    required = ["date", Y, *SOURCE_COLUMNS.values()]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(missing)}")

    raw = raw[required].copy()
    dates = pd.to_datetime(raw.pop("date"), errors="raise")
    if dates.isna().any():
        raise ValueError("The CSV contains a missing date.")

    raw.index = pd.PeriodIndex(dates, freq="M", name="month")
    if raw.index.has_duplicates:
        raise ValueError("The CSV contains more than one row for a month.")

    raw = raw.sort_index().apply(pd.to_numeric, errors="coerce")
    raw = raw.replace([np.inf, -np.inf], np.nan)
    raw = raw.rename(columns={v: k for k, v in SOURCE_COLUMNS.items()})

    last_yield = raw[Y].last_valid_index()
    if last_yield is None or last_yield < EVAL_START:
        raise ValueError("No Greek yield observations in the evaluation period.")

    eval_end = min(EVAL_END_REQUESTED, last_yield)
    calendar = pd.period_range(TRAIN_START, eval_end, freq="M", name="month")
    raw = raw.reindex(calendar)
    raw[DY] = raw[Y].diff()
    raw["naive"] = raw[Y].shift(1)

    return raw, last_yield, eval_end


def difference(series, order):
    for _ in range(order):
        series = series.diff()
    return series


def longest_complete_run(series):
    valid = series.notna()
    groups = valid.ne(valid.shift(fill_value=False)).cumsum()
    blocks = (block.dropna() for _, block in series.groupby(groups))
    return max(blocks, key=len, default=series.iloc[:0])


def select_difference_order(series, name):
    results = []

    for order in range(MAX_DIFFERENCE + 1):
        sample = longest_complete_run(difference(series, order))
        if len(sample) < 30 or sample.nunique() < 2:
            results.append(f"d={order}: insufficient usable data")
            continue

        try:
            adf_p = adfuller(sample, regression="c", autolag="AIC")[1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InterpolationWarning)
                kpss_p = kpss(sample, regression="c", nlags="auto")[1]
        except (ValueError, np.linalg.LinAlgError) as exc:
            results.append(f"d={order}: {exc}")
            continue

        results.append(f"d={order}: ADF p={adf_p:.4g}, KPSS p={kpss_p:.4g}")
        if adf_p < ALPHA <= kpss_p:
            return order

    raise ValueError(
        f"No differencing order passed both tests for {name}. "
        + " | ".join(results)
    )


def feature_name(variable, lag):
    return f"{variable}_lag{lag}"


def build_features(raw, diff_orders):
    data = raw[[Y, DY]].copy()
    for variable in SOURCE_COLUMNS:
        transformed = difference(raw[variable], diff_orders.get(variable, 0))
        for lag in range(MIN_LAG.get(variable, 1), MAX_LAG + 1):
            data[feature_name(variable, lag)] = transformed.shift(lag)
    return data


# ============================================================
# MODEL SELECTION — INITIAL SAMPLE ONLY
# ============================================================

def lag_choices(model_name, variables):
    choices = []
    for variable in variables:
        if model_name in FIXED_BASE_LAG_MODELS and variable in BASE:
            choices.append((1,))
        else:
            choices.append(range(MIN_LAG.get(variable, 1), MAX_LAG + 1))
    return choices


def make_fitter(train, target, features):
    x = train.loc[:, features].copy()
    x.insert(0, "const", 1.0)
    return sm.OLS(train[target], x, missing="raise")


def select_model(name, target, variables, data):
    choices = lag_choices(name, variables)
    candidate_features = [
        feature_name(variable, lag)
        for variable, options in zip(variables, choices)
        for lag in range(MIN_LAG.get(variable, 1), max(options) + 1)
    ]
    required = [target, *candidate_features]

    # Every candidate for a specification uses the same initial rows.
    train = data.loc[TRAIN_START:TRAIN_END].dropna(subset=required)
    if len(train) <= len(candidate_features) + 10:
        raise ValueError(f"Too few complete initial observations for {name}.")

    best = None
    for orders in product(*choices):
        terms = [
            (variable, lag)
            for variable, last_lag in zip(variables, orders)
            for lag in range(MIN_LAG.get(variable, 1), last_lag + 1)
        ]
        features = [feature_name(variable, lag) for variable, lag in terms]
        fit = make_fitter(train, target, features).fit()

        if fit.model.rank < len(features) + 1 or not np.isfinite(fit.bic):
            continue

        if best is None or fit.bic < best["fit"].bic:
            best = {
                "target": target,
                "terms": terms,
                "features": features,
                "required": required,
                "fit": fit,
            }

    if best is None:
        raise ValueError(f"No valid BIC candidate for {name}.")

    return best


def equation(config, diff_orders):
    is_difference = config["target"] == DY
    lhs = "ΔYₜ" if is_difference else "Yₜ"
    terms = []

    for i, (variable, lag) in enumerate(config["terms"], start=1):
        order = diff_orders.get(variable, 0) if is_difference else 0
        prefix = ("", "Δ", "Δ²")[order]
        beta = str(i).translate(SUBSCRIPT)
        terms.append(f"β{beta}({prefix}{variable}_lag{lag})")

    lines = [f"{lhs} = β₀ + " + " + ".join(terms[:2])]
    for i in range(2, len(terms), 2):
        lines.append("      + " + " + ".join(terms[i:i + 2]))
    lines[-1] += " + εₜ"
    return "\n".join(lines)


# ============================================================
# ONE-MONTH-AHEAD FORECASTS
# ============================================================

def forecast_model(raw, data, config, targets, window_size):
    target = config["target"]
    features = config["features"]
    predictions = pd.Series(np.nan, index=targets, dtype=float)
    training_indices = {}

    for month in targets:
        origin = month - 1
        start = TRAIN_START if window_size is None else max(
            TRAIN_START, origin - (window_size - 1)
        )

        actual = raw.at[month, Y]
        previous = raw.at[month, "naive"]
        next_x = data.loc[[month], features]

        if pd.isna(actual) or pd.isna(previous) or next_x.isna().any().any():
            continue

        train = data.loc[start:origin].dropna(subset=config["required"])
        if len(train) <= len(features) + 10:
            continue

        fit = make_fitter(train, target, features).fit()
        if fit.model.rank < len(features) + 1:
            continue

        next_x = next_x.copy()
        next_x.insert(0, "const", 1.0)
        prediction = float(fit.predict(next_x).iloc[0])

        if target == DY:
            prediction += previous

        if np.isfinite(prediction):
            predictions.at[month] = prediction
            training_indices[month] = train.index

    return predictions, training_indices


def forecast_metrics(results, label):
    actual = results["actual"]
    error = actual - results[label]
    mse = float(error.pow(2).mean())
    mean_mse = float((actual - actual.mean()).pow(2).mean())
    naive_mse = float((actual - results["Naive"]).pow(2).mean())

    return {
        "RMSE_pp": np.sqrt(mse),
        "MAE_pp": error.abs().mean(),
        "OOS_R2_Standard": 1 - mse / mean_mse if mean_mse > 0 else np.nan,
        "OOS_R2_vs_Naive": 1 - mse / naive_mse if naive_mse > 0 else np.nan,
    }


# ============================================================
# CLARK–WEST — UNEMPLOYMENT COMPARISONS
# ============================================================

def clark_west(results, restricted, unrestricted, targets):
    actual = results["actual"]
    f_r = results[restricted]
    f_u = results[unrestricted]

    adjusted = (actual - f_r).pow(2) - (actual - f_u).pow(2)
    adjusted += (f_r - f_u).pow(2)

    n = len(adjusted)
    if n <= CW_HAC_LAGS + 1:
        return None

    mean = float(adjusted.mean())

    # Preserve calendar lag distances when evaluation months are missing.
    scores = (adjusted - mean).reindex(targets).fillna(0.0).to_numpy()
    variance_sum = float(scores @ scores)

    for lag in range(1, CW_HAC_LAGS + 1):
        weight = 1 - lag / (CW_HAC_LAGS + 1)
        variance_sum += 2 * weight * float(scores[lag:] @ scores[:-lag])

    if not np.isfinite(variance_sum) or variance_sum <= 0:
        return None

    statistic = mean / (np.sqrt(variance_sum) / n)
    return statistic, float(norm.sf(statistic))


def unemployment_comparison(
    model, window, configs, training_indices, results, targets
):
    restricted_model = CW_COMPARISONS.get(model)
    if restricted_model is None:
        return

    restricted = f"{restricted_model}__{window}"
    unrestricted = f"{model}__{window}"

    restricted_features = set(configs[restricted_model]["features"])
    unrestricted_features = set(configs[model]["features"])

    if not restricted_features < unrestricted_features:
        print("Clark–West: N/A — BIC-selected equations are not nested.")
        return

    if any(
        not training_indices[restricted][month].equals(
            training_indices[unrestricted][month]
        )
        for month in results.index
    ):
        print("Clark–West: N/A — the models use different estimation rows.")
        return

    test = clark_west(results, restricted, unrestricted, targets)
    if test is None:
        print("Clark–West: N/A — standard error could not be estimated.")
        return

    statistic, p_value = test
    note = "; levels, exploratory" if configs[model]["target"] == Y else ""
    print(
        f"Clark–West vs {restricted_model}{note}: "
        f"stat = {statistic:+.4f}, one-sided p = {p_value:.4g}"
    )


# ============================================================
# OUTPUT
# ============================================================

def print_forecast_metrics(metrics):
    print(f"RMSE:                  {metrics['RMSE_pp']:.4f} pp")
    print(f"MAE:                   {metrics['MAE_pp']:.4f} pp")
    print(f"OOS R² vs period mean: {metrics['OOS_R2_Standard']:.4f}")
    print(f"OOS R² vs naïve:       {metrics['OOS_R2_vs_Naive']:.4f}")


def main():
    raw, last_yield, eval_end = load_data()
    targets = pd.period_range(EVAL_START, eval_end, freq="M", name="month")

    diff_orders = BASE_DIFF_ORDERS.copy()
    for variable in ("vix", "manufacturing_growth"):
        initial_series = raw.loc[TRAIN_START:TRAIN_END, variable]
        diff_orders[variable] = select_difference_order(initial_series, variable)

    prepared = {
        Y: build_features(raw, {}),
        DY: build_features(raw, diff_orders),
    }

    print(f"Initial estimation and lag selection: {TRAIN_START} to {TRAIN_END}")
    print(f"Requested evaluation: {EVAL_START} to {EVAL_END_REQUESTED}")
    print(f"Last available Greek yield in CSV: {last_yield}")
    print("Forecast horizon: one month ahead")
    print(
        "M6 differencing orders: "
        f"VIX d={diff_orders['vix']}, "
        f"manufacturing growth d={diff_orders['manufacturing_growth']}"
    )
    print("Manufacturing lag 2 is an assumption, not a release-date check.")
    print("Selecting lags and fitting monthly forecasts...")

    configs = {}
    training_indices = {}
    prediction_columns = {
        "actual": raw[Y].reindex(targets),
        "Naive": raw["naive"].reindex(targets),
    }

    for name, (target, variables) in MODELS.items():
        data = prepared[target]
        config = select_model(name, target, variables, data)
        configs[name] = config

        for window, window_size in WINDOWS.items():
            label = f"{name}__{window}"
            predictions, rows_used = forecast_model(
                raw, data, config, targets, window_size
            )
            if not predictions.notna().any():
                raise ValueError(f"No valid forecasts for {label}.")

            prediction_columns[label] = predictions
            training_indices[label] = rows_used

    all_forecasts = pd.DataFrame(prediction_columns, index=targets)
    results = all_forecasts.dropna()

    if results.empty:
        raise ValueError("No months can be scored for all configurations.")

    used_start = results.index.min()
    used_end = results.index.max()
    excluded = targets.difference(results.index)

    print(f"\nEvaluation actually scored: {used_start} to {used_end}")
    print(f"Common months scored: {len(results)} / {len(targets)}")
    if eval_end < EVAL_END_REQUESTED:
        print(f"Requested months after {eval_end} are unavailable for scoring.")
    if len(excluded):
        print("Excluded months within the available span:")
        print("  " + ", ".join(map(str, excluded)))

    print("All forecast errors are measured on yield levels.")
    print("Initial AIC/BIC are not comparable across different targets or samples.")

    metrics_rows = []

    for name, config in configs.items():
        fit = config["fit"]
        initial_rows = fit.model.data.row_labels

        for window in WINDOWS:
            label = f"{name}__{window}"
            metrics = forecast_metrics(results, label)

            print(f"\nMODEL {name} — {window}")
            print(equation(config, diff_orders))
            print(
                f"Initial fit: {initial_rows.min()} to {initial_rows.max()} "
                f"(N={int(fit.nobs)})"
            )
            print(
                f"Initial R²: {fit.rsquared:.4f}  |  "
                f"Adjusted R²: {fit.rsquared_adj:.4f}"
            )
            print(f"Initial AIC: {fit.aic:.4f}  |  BIC: {fit.bic:.4f}")
            print(f"OOS: {used_start} to {used_end} (N={len(results)})")
            print_forecast_metrics(metrics)

            unemployment_comparison(
                name, window, configs, training_indices, results, targets
            )

            metrics_rows.append({
                "Model": name,
                "Window": window,
                "Initial_Start": str(initial_rows.min()),
                "Initial_End": str(initial_rows.max()),
                "Initial_N": int(fit.nobs),
                "Initial_R2": fit.rsquared,
                "Initial_Adjusted_R2": fit.rsquared_adj,
                "Initial_AIC": fit.aic,
                "Initial_BIC": fit.bic,
                "Evaluation_Start": str(used_start),
                "Evaluation_End": str(used_end),
                "Evaluation_N": len(results),
                **metrics,
            })

    naive_metrics = forecast_metrics(results, "Naive")

    print("\nNAÏVE BENCHMARK")
    print("Ŷₜ = Yₜ₋₁")
    print("Initial R² / AIC / BIC: N/A — no regression fitted.")
    print(f"OOS: {used_start} to {used_end} (N={len(results)})")
    print_forecast_metrics(naive_metrics)

    metrics_rows.append({
        "Model": "Naive",
        "Window": "",
        "Evaluation_Start": str(used_start),
        "Evaluation_End": str(used_end),
        "Evaluation_N": len(results),
        **naive_metrics,
    })

    metrics_table = pd.DataFrame(metrics_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = OUTPUT_DIR / "simple_model_metrics.csv"
    forecasts_path = OUTPUT_DIR / "simple_model_forecasts.csv"

    export = all_forecasts.copy()
    export["included_in_evaluation"] = export.index.isin(results.index)
    for label in prediction_columns:
        if label != "actual":
            export[f"error_{label}"] = export["actual"] - export[label]

    metrics_table.to_csv(metrics_path, index=False)
    export.to_csv(forecasts_path, index_label="month")

    print(f"\nMetrics saved to: {metrics_path}")
    print(f"Forecasts and evaluation flags saved to: {forecasts_path}")


if __name__ == "__main__":
    main()