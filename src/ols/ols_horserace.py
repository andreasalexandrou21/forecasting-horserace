
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from scipy.stats import jarque_bera
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey,
    acorr_ljungbox,
    het_breuschpagan,
    het_white,
    het_arch,
)

import ols_helper as ols


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_START = pd.Period("2001-01", freq="M")
FIRST_TARGET = pd.Period("2015-01", freq="M")
LAST_TARGET = pd.Period("2025-11", freq="M")

MAX_LAG = 6

# None = expanding window
# 60 = rolling five years
# 120 = rolling ten years
WINDOWS = {
    "Expanding": None,
    "Rolling_60": 60,
    "Rolling_120": 120,
}

TARGET_LEVEL = "gr10y_yield_pct"
TARGET_CHANGE = "gr10y_yield_change"

ALL_VARIABLES = [
    "inflation",
    "german_yield",
    "unemployment",
    "interbank",
]

# ==========================================
# 2. DEFINE THE FOUR MODELS
# ==========================================

MODEL_CONFIGS = {
    "M1_Levels_NoUnemp": {
        "target": TARGET_LEVEL,
        "stationary": False,
        "variables": [
            "inflation", "german_yield", "interbank"
        ],
    },
    "M2_Levels_Unemp": {
        "target": TARGET_LEVEL,
        "stationary": False,
        "variables": ALL_VARIABLES,
    },
    "M3_Diff_NoUnemp": {
        "target": TARGET_CHANGE,
        "stationary": True,
        "variables": [
            "inflation", "german_yield", "interbank"
        ],
    },
    "M4_Diff_Unemp": {
        "target": TARGET_CHANGE,
        "stationary": True,
        "variables": ALL_VARIABLES,
    },
}

# ==========================================
# 3. LOAD AND PREPARE DATA
# ==========================================

raw = ols.load_data(
    ROOT / "data" / "fred_raw.csv"
)

raw[TARGET_CHANGE] = (
    raw[TARGET_LEVEL].diff()
)

difference_schemes = {
    False: {
        "inflation": 0,
        "german_yield": 0,
        "unemployment": 0,
        "interbank": 0,
    },
    True: {
        "inflation": 1,
        "german_yield": 1,
        "unemployment": 2,
        "interbank": 1,
    },
}

prepared = {}

for stationary, orders in difference_schemes.items():
    prepared[stationary] = ols.create_lags(
        raw.copy(),
        max_lag=MAX_LAG,
        difference_orders=orders,
    )


# ==========================================
# 4. SELECT LAGS USING INITIAL TRAINING DATA
# ==========================================

INITIAL_ORIGIN = FIRST_TARGET - 1

for model_name, config in MODEL_CONFIGS.items():

    data = prepared[config["stationary"]]

    best_orders, best_bic = ols.select_lags(
        df=data,
        target=config["target"],
        variables=config["variables"],
        max_lag=MAX_LAG,
        start=TRAIN_START,
        end=INITIAL_ORIGIN,
        include_crisis=False,
    )

    config["lag_orders"] = best_orders

    config["features"] = [
        f"{variable}_lag{lag}"
        for variable, order in best_orders.items()
        for lag in range(1, order + 1)
    ]

    config["formula"] = (
        config["target"]
        + " ~ "
        + " + ".join(config["features"])
    )

    # Fixed common sample for candidate lag selection
    config["required_columns"] = [
        config["target"],
        *[
            f"{variable}_lag{lag}"
            for variable in config["variables"]
            for lag in range(1, MAX_LAG + 1)
        ],
    ]

    print(f"\n{model_name}")
    print("Selected lags:", best_orders)
    print(f"Initial BIC: {best_bic:.4f}")


# ==========================================
# 5. RESIDUAL DIAGNOSTIC FUNCTION
# ==========================================

def diagnostics(model):

    residuals = np.asarray(model.resid)
    exog = model.model.exog

    # Serial correlation: Breusch-Godfrey
    bg = acorr_breusch_godfrey(
        model, nlags=4
    )

    # Serial correlation: Ljung-Box
    lb = acorr_ljungbox(
        residuals,
        lags=[4],
        return_df=True,
    )

    # Heteroskedasticity: Breusch-Pagan
    bp = het_breuschpagan(
        residuals, exog
    )

    # Heteroskedasticity: White
    try:
        white = het_white(residuals, exog)
        white_p = float(white[1])
    except (ValueError, AssertionError):
        white_p = np.nan

    # Conditional heteroskedasticity: ARCH
    arch = het_arch(residuals, nlags=4)

    # Residual normality
    jb = jarque_bera(residuals)

    return {
        "n_obs": int(model.nobs),
        "R2": model.rsquared,
        "Adj_R2": model.rsquared_adj,
        "AIC": model.aic,
        "BIC": model.bic,
        "DW": durbin_watson(residuals),
        "BG_p": bg[1],
        "LjungBox_p": lb["lb_pvalue"].iloc[0],
        "BP_p": bp[1],
        "White_p": white_p,
        "ARCH_p": arch[1],
        "JB_p": jb.pvalue,
    }


# ==========================================
# 6. ESTIMATION WINDOW HELPER
# ==========================================

def get_training_sample(
    data, origin, window, required_columns
):

    if window is None:
        start = TRAIN_START
    else:
        start = origin - (window - 1)

    sample = data.loc[
        start:origin
    ].dropna(subset=required_columns)

    return sample


# ==========================================
# 7. AUTOMATED FORECASTING
# ==========================================

forecast_records = []
diagnostic_records = []

targets = pd.period_range(
    FIRST_TARGET,
    LAST_TARGET,
    freq="M",
)

for model_name, config in MODEL_CONFIGS.items():

    data = prepared[config["stationary"]]
    features = config["features"]

    for window_name, window in WINDOWS.items():

        fitted_records = []

        for target in targets:

            origin = target - 1

            train = get_training_sample(
                data=data,
                origin=origin,
                window=window,
                required_columns=config["required_columns"],
            )

            next_x = data.reindex(
                [target]
            )[features]

            previous_yield = raw[TARGET_LEVEL].get(
                origin, np.nan
            )

            actual_yield = raw[TARGET_LEVEL].get(
                target, np.nan
            )

            # Do not evaluate missing months
            if (
                len(train) <= len(features) + 5
                or next_x.isna().any().any()
                or pd.isna(previous_yield)
                or pd.isna(actual_yield)
            ):
                continue

            # Re-estimate regression at each forecast origin
            model = smf.ols(
                config["formula"],
                data=train,
            ).fit()

            predicted = float(
                model.predict(next_x).iloc[0]
            )

            # Convert model prediction to YIELD LEVEL
            if config["stationary"]:
                forecast_yield = (
                    previous_yield + predicted
                )
            else:
                forecast_yield = predicted

            error = actual_yield - forecast_yield

            forecast_records.append({
                "target": str(target),
                "model": model_name,
                "window": window_name,
                "actual": actual_yield,
                "forecast": forecast_yield,
                "error": error,
            })

            fitted_records.append(
                (target, model)
            )

        # Diagnostic snapshots:
        # first and last successful fitted forecasts
        if fitted_records:

            snapshots = {
                "First": fitted_records[0],
                "Last": fitted_records[-1],
            }

            for snapshot_name, (
                snapshot_date, snapshot_model
            ) in snapshots.items():

                diagnostic_records.append({
                    "model": model_name,
                    "window": window_name,
                    "snapshot": snapshot_name,
                    "forecast_month": str(snapshot_date),
                    **diagnostics(snapshot_model),
                })


# ==========================================
# 8. FAIR COMMON-MONTH COMPARISON
# ==========================================

forecasts = pd.DataFrame(forecast_records)

if forecasts.empty:
    raise ValueError("No valid forecasts generated.")

forecasts["configuration"] = (
    forecasts["model"] + "__" + forecasts["window"]
)

wide = forecasts.pivot(
    index="target",
    columns="configuration",
    values="forecast",
)

# Only months forecastable by every configuration
wide = wide.dropna()

# Retrieve observed yields for common months
actual = pd.Series(
    {
        month: raw.loc[
            pd.Period(month, freq="M"),
            TARGET_LEVEL
        ]
        for month in wide.index
    },
    name="actual",
)

previous = pd.Series(
    {
        month: raw.loc[
            pd.Period(month, freq="M") - 1,
            TARGET_LEVEL
        ]
        for month in wide.index
    },
    name="Naive",
)

wide["Naive"] = previous
wide["actual"] = actual

# ==========================================
# 9. RMSE, MAE, BIAS, OOS R2
# ==========================================

naive_errors = wide["actual"] - wide["Naive"]
naive_mse = np.mean(naive_errors ** 2)

metric_records = []

for configuration in [
    col for col in wide.columns
    if col != "actual"
]:

    errors = wide["actual"] - wide[configuration]

    mse = np.mean(errors ** 2)

    metric_records.append({
        "Model": configuration,
        "N": len(errors),
        "RMSE_pp": np.sqrt(mse),
        "MAE_pp": np.mean(np.abs(errors)),
        "Mean_Error_pp": np.mean(errors),
        "OOS_R2_vs_Naive": (
            1 - mse / naive_mse
            if naive_mse > 0 else np.nan
        ),
    })

metrics = (
    pd.DataFrame(metric_records)
    .sort_values("RMSE_pp")
    .reset_index(drop=True)
)

diagnostics_df = pd.DataFrame(
    diagnostic_records
)

# ==========================================
# 10. SAVE AND PRINT
# ==========================================

print("\n==============================")
print("OUT-OF-SAMPLE FORECAST RESULTS")
print("==============================")

print("First month:", wide.index.min())
print("Last month:", wide.index.max())
print("Common forecast months:", len(wide))

print("\nForecast accuracy (percentage points)")
print(metrics.round(4).to_string(index=False))

print("\n==============================")
print("RESIDUAL DIAGNOSTICS")
print("==============================")

print(
    diagnostics_df.round(4).to_string(
        index=False
    )
)
